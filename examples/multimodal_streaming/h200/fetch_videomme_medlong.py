"""Targeted HTTP-Range ZIP fetcher: pulls TRUE medium & long Video-MME MP4s across chunks 01..06."""
import concurrent.futures
import json
import os
import struct
import urllib.request
import zlib

ITEMS_JSON = "/workspace/open-skydive/data/videomme/videomme_items.json"
OUT = "/workspace/open-skydive/data/videomme/videos_ml"
os.makedirs(OUT, exist_ok=True)

rows = json.loads(open(ITEMS_JSON, encoding="utf-8").read())
vid_dur = {}
for r in rows:
    vid = str(r.get("videoID", r.get("video_id", "")))
    vid_dur[vid] = str(r.get("duration", "")).lower()

target_long = {v for v, d in vid_dur.items() if d == "long"}
target_med = {v for v, d in vid_dur.items() if d == "medium"}
print(f"Catalog: {len(target_long)} long videos, {len(target_med)} medium videos", flush=True)


def inspect_chunk(chunk_idx: int):
    url = f"https://huggingface.co/datasets/lmms-lab/Video-MME/resolve/main/videos_chunked_{chunk_idx:02d}.zip"
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=20) as r:
        final_url = r.geturl()
        total = int(r.headers["Content-Length"])

    def fr(a: int, b: int) -> bytes:
        with urllib.request.urlopen(urllib.request.Request(final_url, headers={"Range": f"bytes={a}-{b}"}), timeout=60) as r:
            return r.read()

    tail = fr(max(0, total - 524288), total - 1)
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd == -1:
        return []
    cd_sz, cd_off = struct.unpack_from("<II", tail, eocd + 12)
    if cd_sz == 0xFFFFFFFF or cd_off == 0xFFFFFFFF:
        loc = tail.rfind(b"PK\x06\x07", 0, eocd)
        z64_off = struct.unpack_from("<Q", tail, loc + 8)[0]
        z64 = fr(z64_off, z64_off + 64)
        cd_sz, cd_off = struct.unpack_from("<QQ", z64, 40)
    cd = fr(cd_off, cd_off + cd_sz - 1)
    hits = []
    pos = 0
    while pos < len(cd) and cd[pos : pos + 4] == b"PK\x01\x02":
        _, _, _, _, cm, _, _, _, csz, usz, fl, el, cl, _, _, _, lo = struct.unpack_from("<4sHHHHHHIIIHHHHHII", cd, pos)
        fn = cd[pos + 46 : pos + 46 + fl].decode("utf-8", "ignore")
        extra = cd[pos + 46 + fl : pos + 46 + fl + el]
        if csz == 0xFFFFFFFF or usz == 0xFFFFFFFF or lo == 0xFFFFFFFF:
            ep = 0
            while ep + 4 <= len(extra):
                hid, hsz = struct.unpack_from("<HH", extra, ep)
                if hid == 1:
                    vals = list(struct.unpack_from("<" + "Q" * (hsz // 8), extra, ep + 4))
                    vi = 0
                    if usz == 0xFFFFFFFF: usz = vals[vi]; vi += 1
                    if csz == 0xFFFFFFFF: csz = vals[vi]; vi += 1
                    if lo == 0xFFFFFFFF: lo = vals[vi]; vi += 1
                    break
                ep += 4 + hsz
        stem = os.path.splitext(os.path.basename(fn))[0]
        dur = vid_dur.get(stem, "")
        if fn.endswith(".mp4") and dur == "long" and csz <= 250_000_000:
            hits.append((dur, final_url, fn, cm, csz, lo))
        pos += 46 + fl + el + cl
    return hits


all_hits = []
for ci in range(1, 7):
    try:
        h = inspect_chunk(ci)
        print(f"  chunk {ci:02d}: {len(h)} LONG MP4s <=250MB", flush=True)
        all_hits.extend(h)
    except Exception as e:
        print(f"  chunk {ci:02d} err: {e}", flush=True)

longs = sorted(all_hits, key=lambda x: x[4])[:4]
picked = longs
print(f"Downloading {len(longs)} LONG real Video-MME MP4s (total {sum(x[4] for x in picked)/1e6:.1f} MB)...", flush=True)


def dl(ent):
    dur, final_url, fn, cm, csz, lo = ent
    out_p = os.path.join(OUT, os.path.basename(fn))
    if os.path.exists(out_p) and os.path.getsize(out_p) > 500_000:
        return dur, os.path.basename(fn), os.path.getsize(out_p)

    def fr(a: int, b: int) -> bytes:
        with urllib.request.urlopen(urllib.request.Request(final_url, headers={"Range": f"bytes={a}-{b}"}), timeout=120) as r:
            return r.read()

    hdr = fr(lo, lo + 29)
    fl, el = struct.unpack_from("<HH", hdr, 26)
    raw = fr(lo + 30 + fl + el, lo + 30 + fl + el + csz - 1)
    data = zlib.decompress(raw, -15) if cm == 8 else raw
    with open(out_p, "wb") as f:
        f.write(data)
    return dur, os.path.basename(fn), len(data)


with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
    for dur, name, sz in ex.map(dl, picked):
        print(f"  [{dur:6s}] saved {name} ({sz/1e6:.1f} MB)", flush=True)
print("DONE! Total medium/long mp4s:", len(os.listdir(OUT)), flush=True)
