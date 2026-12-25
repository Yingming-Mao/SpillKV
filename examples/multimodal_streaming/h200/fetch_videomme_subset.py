"""Fast HTTP-Range ZIP extractor: pulls 24 real Video-MME MP4s (~300 MB) in seconds instead of 5.2 GB."""
import concurrent.futures
import os
import struct
import urllib.request
import zlib

URL = "https://huggingface.co/datasets/lmms-lab/Video-MME/resolve/main/videos_chunked_01.zip"
OUT = "/workspace/open-skydive/data/videomme/videos"
os.makedirs(OUT, exist_ok=True)

req = urllib.request.Request(URL, method="HEAD")
with urllib.request.urlopen(req, timeout=20) as r:
    final_url = r.geturl()
    total = int(r.headers["Content-Length"])
print(f"Total zip size: {total / 1e9:.2f} GB", flush=True)


def fetch_range(start: int, end: int) -> bytes:
    rq = urllib.request.Request(final_url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(rq, timeout=90) as r:
        return r.read()


tail = fetch_range(total - 524288, total - 1)
eocd_pos = tail.rfind(b"PK\x05\x06")
assert eocd_pos != -1, "EOCD not found"
cd_size, cd_offset = struct.unpack_from("<II", tail, eocd_pos + 12)
if cd_size == 0xFFFFFFFF or cd_offset == 0xFFFFFFFF:
    loc_pos = tail.rfind(b"PK\x06\x07", 0, eocd_pos)
    z64_off = struct.unpack_from("<Q", tail, loc_pos + 8)[0]
    z64 = fetch_range(z64_off, z64_off + 64)
    cd_size, cd_offset = struct.unpack_from("<QQ", z64, 40)
print(f"Central Dir: offset={cd_offset}, size={cd_size}", flush=True)

cd = fetch_range(cd_offset, cd_offset + cd_size - 1)
entries = []
pos = 0
while pos < len(cd) and cd[pos : pos + 4] == b"PK\x01\x02":
    _, _, _, _, comp_method, _, _, _, comp_sz, uncomp_sz, fn_len, ex_len, cm_len, _, _, _, loc_off = struct.unpack_from(
        "<4sHHHHHHIIIHHHHHII", cd, pos
    )
    fn = cd[pos + 46 : pos + 46 + fn_len].decode("utf-8", "ignore")
    extra = cd[pos + 46 + fn_len : pos + 46 + fn_len + ex_len]
    if comp_sz == 0xFFFFFFFF or uncomp_sz == 0xFFFFFFFF or loc_off == 0xFFFFFFFF:
        ep = 0
        while ep + 4 <= len(extra):
            hid, hsz = struct.unpack_from("<HH", extra, ep)
            if hid == 1:
                vals = list(struct.unpack_from("<" + "Q" * (hsz // 8), extra, ep + 4))
                vi = 0
                if uncomp_sz == 0xFFFFFFFF:
                    uncomp_sz = vals[vi]
                    vi += 1
                if comp_sz == 0xFFFFFFFF:
                    comp_sz = vals[vi]
                    vi += 1
                if loc_off == 0xFFFFFFFF:
                    loc_off = vals[vi]
                    vi += 1
                break
            ep += 4 + hsz
    if fn.endswith(".mp4") and 1_000_000 <= comp_sz <= 25_000_000:
        entries.append((fn, comp_method, comp_sz, loc_off))
    pos += 46 + fn_len + ex_len + cm_len

print(f"Found {len(entries)} MP4 entries (1-25MB) in chunk 01!", flush=True)
# Pick 24 diverse MP4s (prioritize larger/longer ones up to 25MB)
entries.sort(key=lambda x: x[2], reverse=True)
picked = entries[:24]


def dl_one(ent):
    fn, method, csz, loff = ent
    out_p = os.path.join(OUT, os.path.basename(fn))
    if os.path.exists(out_p) and os.path.getsize(out_p) > 500_000:
        return os.path.basename(fn), os.path.getsize(out_p)
    hdr = fetch_range(loff, loff + 30 - 1)
    fn_l, ex_l = struct.unpack_from("<HH", hdr, 26)
    data_off = loff + 30 + fn_l + ex_l
    raw = fetch_range(data_off, data_off + csz - 1)
    data = zlib.decompress(raw, -15) if method == 8 else raw
    with open(out_p, "wb") as f:
        f.write(data)
    return os.path.basename(fn), len(data)


with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    for name, sz in ex.map(dl_one, picked):
        print(f"  saved {name} ({sz / 1e6:.1f} MB)", flush=True)
print("DONE! Total mp4s:", len(os.listdir(OUT)), flush=True)
