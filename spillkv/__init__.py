"""SpillKV: Unified Three-Track O(1) GPU-Memory Long-Context Inference.

- Track 1+2 (Write-Time): `DeepDynamicRouterB8` + Plain-Text L3 (`spillkv.spillkv_router`)
- Track 3   (Read-Time):  `QFStreamReader` (`spillkv.qf_stream`) — zero training, zero weight edits!
"""
from spillkv.qf_stream.reader import QFStreamReader, read_document
from spillkv.spillkv_router.router import DeepDynamicRouterB8, load_pretrained_router
from spillkv.spillkv_router.session import WriteTimeSession

__version__ = "0.3.2"
__all__ = [
    "QFStreamReader",
    "read_document",
    "WriteTimeSession",
    "DeepDynamicRouterB8",
    "load_pretrained_router",
]
