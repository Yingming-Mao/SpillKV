"""High-level 5-line Python SDK for Read-Time Dual-Channel QF-Stream (O(1) GPU HBM up to 1M+ tokens).

Zero training, zero weight edits, single GPU by default.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

_TEXT_EXTS = {
    ".txt", ".md", ".py", ".js", ".ts", ".tsx", ".jsx", ".json", ".yaml", ".yml",
    ".toml", ".csv", ".tex", ".rst", ".c", ".cpp", ".h", ".hpp", ".go", ".rs",
    ".java", ".sh", ".sql", ".log", ".html", ".xml",
}


def load_corpus_text(
    source: Union[str, Path, Iterable[Union[str, Path]]],
    max_chars: Optional[int] = None,
) -> str:
    """Load a local file, a directory tree of text/code files, or an iterable of paths.

    Raises FileNotFoundError if a path does not exist (never silently treats a typo path as inline text).
    """
    if isinstance(source, (str, Path)):
        p = Path(source)
        if not p.exists():
            raise FileNotFoundError(f"Source path not found: {source}")
        if p.is_file():
            text = p.read_text(encoding="utf-8", errors="replace")
        else:
            parts: List[str] = []
            for fp in sorted(p.rglob("*")):
                if fp.is_file() and fp.suffix.lower() in _TEXT_EXTS and not any(
                    seg.startswith(".") or seg in ("__pycache__", "node_modules", ".venv")
                    for seg in fp.parts
                ):
                    rel = fp.relative_to(p)
                    body = fp.read_text(encoding="utf-8", errors="replace")
                    parts.append(f"=== FILE: {rel} ===\n{body}\n")
            if not parts:
                raise ValueError(f"No supported text/code files found inside directory: {source}")
            text = "\n".join(parts)
    else:
        parts = [load_corpus_text(item) for item in source]
        text = "\n\n".join(parts)

    if max_chars is not None and len(text) > max_chars:
        text = text[:max_chars]
    return text


def _build_chat_parts(tok: Any) -> Dict[str, Any]:
    sys_msg = (
        "You are a precise, thorough assistant. Answer the user's question concisely and accurately "
        "based strictly on the provided context. Keep your reasoning focused and concise before giving the final answer."
    )
    msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": "Context:\n__CTX__\n\nQuestion: __Q__"},
    ]
    rendered = tok.apply_chat_template(
        msgs, enable_thinking=True, tokenize=False, add_generation_prompt=True
    )
    sys_prefix = rendered.split("<|im_start|>user\n", 1)[0] + "<|im_start|>user\n"
    q_suffix = rendered.split("__Q__", 1)[1]
    return {
        "sys_prefix": sys_prefix,
        "sys_ids": tok.encode(sys_prefix, add_special_tokens=False),
        "q_suffix": q_suffix,
    }


class QFStreamReader:
    """Zero-training Dual-Channel QF-Stream reader over 128K-1M+ local text/directory archives.

    Example (5 lines):
        from spillkv import QFStreamReader
        reader = QFStreamReader("Qwen/Qwen3.5-9B")
        res = reader.ask("./my_1m_docs/", "Summarize the key financial risks across all reports.")
        print(res["answer"])
    """

    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen3.5-9B",
        l2_budget_tokens: int = 16384,
        chunk_size: int = 4096,
        page_size: int = 128,
        device_map: Optional[object] = None,
        local_files_only: bool = False,
    ):
        if l2_budget_tokens <= 0 or chunk_size <= 0 or page_size <= 0:
            raise ValueError("l2_budget_tokens, chunk_size, and page_size must all be positive integers.")
        from spillkv.qf_stream.backbone import SpillQwen35BMoEEngine
        from spillkv.qf_stream.engine import NeuralStreamingSession

        self.model_name = model_name_or_path
        self.l2_budget_tokens = int(l2_budget_tokens)
        self.chunk_size = int(chunk_size)
        self.page_size = int(page_size)
        self.eng = SpillQwen35BMoEEngine(
            model_name_or_path, device_map=device_map, local_files_only=local_files_only
        )
        self.sess = NeuralStreamingSession(self.eng)
        self.chat = _build_chat_parts(self.eng.tok)

    def ask(
        self,
        source: Optional[Union[str, Path, Iterable[Union[str, Path]]]] = None,
        question: str = "",
        *,
        inline_text: Optional[str] = None,
        max_new_tokens: int = 1024,
        temperature: float = 0.6,
        top_p: float = 0.95,
        max_context_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Stream `source` (file/directory) or `inline_text` in O(1) GPU HBM and answer `question`."""
        import torch

        if not question.strip():
            raise ValueError("`question` must be a non-empty string.")
        if max_new_tokens <= 0:
            raise ValueError("`max_new_tokens` must be positive.")
        if inline_text is not None:
            text = inline_text
        elif source is not None:
            text = load_corpus_text(source)
        else:
            raise ValueError("Provide either `source` (file/dir path) or `inline_text=`.")

        t_load0 = time.perf_counter()
        ctx_ids = self.eng.tok.encode(text, add_special_tokens=False)
        if max_context_tokens is not None:
            if max_context_tokens <= 0:
                raise ValueError("`max_context_tokens` must be positive.")
            ctx_ids = ctx_ids[:max_context_tokens]
        load_tok_s = time.perf_counter() - t_load0

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        t_scan0 = time.perf_counter()
        scan_info = self.sess.stream_read_document(
            sys_ids=self.chat["sys_ids"],
            ctx_ids=ctx_ids,
            query_text=question,
            scorer="qprobe_rescore",
            pin_query=False,
            page_size=self.page_size,
            chunk_size=self.chunk_size,
            max_l2_toks=self.l2_budget_tokens,
            include_l2_in_probe=True,
            reset_gdn_after_scan=False,
        )
        scan_s = time.perf_counter() - t_scan0
        actual_l2_toks = int(scan_info.get("l2_toks", min(len(ctx_ids), self.l2_budget_tokens)))

        reask_ids = self.eng.tok.encode(
            f"\n\nQuestion: {question}{self.chat['q_suffix']}", add_special_tokens=False
        )
        reserve = min(256, max(16, max_new_tokens // 4))
        dec = self.sess.fair_decode(
            reask_ids,
            max_total_toks=max_new_tokens,
            reserve_ans=reserve,
            temp=temperature,
            top_p=top_p,
            rep_pen=1.05,
        )
        ans = dec["ans"].split("</think>")[-1].strip() if "</think>" in dec["ans"] else dec["ans"].strip()
        peak_gib = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0

        return {
            "answer": ans,
            "raw_output": dec["ans"],
            "context_tokens": len(ctx_ids),
            "l2_tokens": actual_l2_toks,
            "load_tokenize_s": round(load_tok_s, 2),
            "scan_s": round(scan_s, 2),
            "total_s": round(time.perf_counter() - t_load0, 2),
            "peak_hbm_gib": round(peak_gib, 2),
        }


def read_document(
    source: Union[str, Path],
    question: str,
    model: str = "Qwen/Qwen3.5-9B",
    l2_budget_tokens: int = 16384,
) -> str:
    """One-call convenience wrapper around `QFStreamReader`."""
    reader = QFStreamReader(model_name_or_path=model, l2_budget_tokens=l2_budget_tokens)
    return reader.ask(source, question)["answer"]
