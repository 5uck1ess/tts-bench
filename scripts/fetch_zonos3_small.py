"""Fetch the parts of Zyphra/ZONOS3-Small that runners/zonos3_small_runner.py needs (~38 GB, not 123 GB).

The Transformers shards at the repo root interleave 4.9 GB of dense tensors with 118 GB of bf16
experts. The runner takes its experts from Zyphra's own NVFP4 file, so this reads only the dense
tensors, by HTTP range, into one `model.safetensors` with their Transformers names unchanged.

    python scripts/fetch_zonos3_small.py models/zonos3_small
"""

import http.client
import json
import struct
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

REPO = "Zyphra/ZONOS3-Small"
REVISION = "39209811e793187767dc8cd633aee2314c5b44ae"
CODEC_REPO = "Zyphra/ZAC-1"
CODEC_REVISION = "3acf2d66a636d03881d23115ddf05c20b02ae2d8"
BASE = f"https://huggingface.co/{REPO}/resolve/{REVISION}/"


def _range(path, start, end):
    """Bytes [start, end) of a repo file; retried, and the length is checked."""
    for attempt in range(5):
        try:
            req = urllib.request.Request(BASE + path, headers={"Range": f"bytes={start}-{end - 1}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    raise OSError(f"{path}: expected HTTP 206, got {r.status}")
                data = r.read()
            if len(data) != end - start:
                raise OSError(f"{path}: short read {len(data)} of {end - start}")
            return data
        except (OSError, http.client.HTTPException):     # IncompleteRead is not an OSError
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def _header(shard):
    n = struct.unpack("<Q", _range(shard, 0, 8))[0]
    return shard, 8 + n, json.loads(_range(shard, 8, 8 + n))


def fetch_dense(out: Path):
    index = json.loads(Path(hf_hub_download(REPO, "model.safetensors.index.json", revision=REVISION)).read_text())
    with ThreadPoolExecutor(12) as ex:
        headers = list(ex.map(_header, sorted(set(index["weight_map"].values()))))
    header, jobs, pos = {"__metadata__": {"format": "pt"}}, [], 0
    for shard, base, tensors in headers:
        for name, t in tensors.items():
            if name == "__metadata__" or ".experts." in name:
                continue
            a, b = t["data_offsets"]
            header[name] = {"dtype": t["dtype"], "shape": t["shape"], "data_offsets": [pos, pos + b - a]}
            if jobs and jobs[-1][0] == shard and jobs[-1][2] == base + a:
                jobs[-1][2] = base + b      # adjacent in the shard and in the output: one request
            else:
                jobs.append([shard, base + a, base + b, pos])
            pos += b - a
    blob = json.dumps(header).encode()
    blob += b" " * (-len(blob) % 8)
    tmp = out.with_suffix(".partial")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(blob)) + blob)
        f.truncate(8 + len(blob) + pos)

    def run(job):
        shard, a, b, at = job
        with open(tmp, "r+b") as f:
            f.seek(8 + len(blob) + at)
            f.write(_range(shard, a, b))

    with ThreadPoolExecutor(12) as ex:
        list(ex.map(run, jobs))
    tmp.replace(out)


def main():
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as ex:
        parts = [
            ex.submit(snapshot_download, REPO, revision=REVISION, local_dir=root, allow_patterns=[
                "config.json", "generation_config.json", "processor_config.json", "tokenizer*.json",
                "chat_template.jinja", "zonos3/lm_experts_nvfp4.safetensors"]),
            ex.submit(snapshot_download, CODEC_REPO, revision=CODEC_REVISION, local_dir=root / "zac1",
                      allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"]),
        ]
        if not (root / "model.safetensors").exists():
            parts.append(ex.submit(fetch_dense, root / "model.safetensors"))
        for p in parts:
            p.result()
    print("zonos3_small weights ok")


if __name__ == "__main__":
    main()
