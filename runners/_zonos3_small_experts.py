"""RAM-resident NVFP4 experts for ZONOS3-Small, with a GPU cache (used by zonos3_small_runner).

Stock Transformers holds the 61B model's experts as 118 GB of bf16 on the device. This module
replaces only `Zonos3SmallExperts`: the experts are Zyphra's own NVFP4 file (33 GB, W4A16), kept
packed in pinned system RAM, and copied to a packed GPU cache when the router picks them. Routing,
attention, sampling and the codec stay stock Transformers.

Format (upstream zonos3/nvfp4.py): W[r, c] = E2M1[code] * block_scale[r, c // 16] * global_scale,
two codes per byte with the even column in the low nibble, block_scale in float8 e4m3. The rows of
w13 interleave as (up_i, gate_i), unlike the Transformers weights, which are [gate ; up]; read in the
wrong order the model still runs and emits noise. Checked against the bf16 experts: 8% weight error.
"""

import json
import struct
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import torch
from torch import nn

LATENT, INNER, GROUP = 640, 2560, 16
SHAPES = {"w13": (2 * INNER, LATENT), "w2": (LATENT, INNER)}
MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _layout():
    """Byte ranges of one expert's blob: packed codes, block scales, global scale, per matrix."""
    at, out = 0, {}
    for name, (rows, cols) in SHAPES.items():
        for part, size in (("global_scale", 4), ("packed", rows * cols // 2), ("block_scale", rows * cols // GROUP)):
            out[name, part] = (at, at + size)
            at += size
    return out, at + (-at % 4096)


LAYOUT, BLOB = _layout()
PER_CHUNK = 1024 ** 3 // BLOB       # 387 experts


class ExpertStore:
    """All experts: packed blobs in pinned RAM, plus an LRU cache of blobs on the GPU."""

    def __init__(self, path, num_layers, num_experts, cache_gb, group_size=32, device="cuda"):
        self.device, self.group_size, self.num_experts = device, group_size, num_experts
        # Chunks of just under 1 GiB: PyTorch rounds a pinned allocation up to a power of two, so one buffer
        # per layer (0.66 GiB) pinned 47 GiB for 31 GiB of experts.
        total = (num_layers - 1) * num_experts
        self.chunks = [torch.empty(min(PER_CHUNK, total - i), BLOB, dtype=torch.uint8, pin_memory=True)
                       for i in range(0, total, PER_CHUNK)]
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(lambda layer: self._read_layer(path, layer), range(1, num_layers)))
        slots = int(cache_gb * 1024 ** 3) // BLOB
        if slots < num_experts:
            raise ValueError(f"expert cache of {cache_gb} GB is under one layer ({num_experts} experts)")
        self.cache = torch.empty(slots, BLOB, dtype=torch.uint8, device=device)
        self.staging = torch.empty(group_size, BLOB, dtype=torch.uint8, device=device)
        self.free = list(range(slots))
        self.where = OrderedDict()      # (layer, expert) -> slot, least recently used first
        self.hits = self.misses = 0

        values = torch.tensor([*MAGNITUDES, *(-m for m in MAGNITUDES)], dtype=torch.bfloat16)
        byte = torch.arange(256)
        pairs = torch.stack((values[byte & 15], values[byte >> 4]), dim=-1).contiguous()
        self.code_pairs = pairs.view(torch.int32).view(-1).to(device)       # byte -> two bf16 weights
        self.scales = byte.to(torch.uint8).view(torch.float8_e4m3fn).float().to(device)

    def _source(self, layer, expert):
        """One expert's blob in pinned RAM. Layer 0 is dense and has none."""
        i = (layer - 1) * self.num_experts + expert
        return self.chunks[i // PER_CHUNK][i % PER_CHUNK]

    def _read_layer(self, path, layer):
        """Plain reads, not safetensors' mmap: mapping this 33 GB file next to the pinned buffers died
        with an access violation in about half the loads on Windows. Straight into the pinned rows: a
        420 MB NumPy buffer per tensor asks for huge pages, and on a long-running Linux box with fragmented
        memory the kernel spent minutes compacting for them."""
        n = self.num_experts
        blobs = [self._source(layer, e).numpy() for e in range(n)]
        with open(path, "rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(size))
            for (name, part), (a, b) in LAYOUT.items():
                start, end = header[f"l{layer}.{name}.{part}"]["data_offsets"]
                if end - start != n * (b - a):
                    raise ValueError(f"l{layer}.{name}.{part}: {end - start} bytes, expected {n * (b - a)}")
                f.seek(8 + size + start)
                for blob in blobs:
                    if f.readinto(blob[a:b]) != b - a:
                        raise OSError(f"{path}: truncated at l{layer}.{name}.{part}")

    def gather(self, layer, experts, keep):
        """Blobs [len(experts), BLOB] on the GPU. `keep` caches the misses; otherwise (a prefill, which
        touches most of the model and would flush the cache) they only pass through once it is full."""
        hit, miss = [], []
        for i, e in enumerate(experts):
            slot = self.where.get((layer, e))
            if slot is None:
                miss.append((i, e))
            else:
                self.where.move_to_end((layer, e))
                hit.append((i, slot))
        self.hits += len(hit)
        self.misses += len(miss)
        slots, staged = [0] * len(experts), []
        for i, slot in hit:
            slots[i] = slot
        for i, e in miss:
            if self.free:
                slot = self.free.pop()
            elif keep:      # hits were just moved to the recent end, so this never evicts them
                slot = self.where.popitem(last=False)[1]
            else:
                self.staging[len(staged)].copy_(self._source(layer, e), non_blocking=True)
                staged.append(i)
                continue
            self.cache[slot].copy_(self._source(layer, e), non_blocking=True)
            self.where[layer, e] = slot
            slots[i] = slot
        blobs = self.cache.index_select(0, torch.tensor(slots, device=self.device))
        if staged:
            blobs[torch.tensor(staged, device=self.device)] = self.staging[: len(staged)]
        return blobs

    def weight(self, blobs, name):
        """bf16 weights [n, rows, cols] of one matrix of each blob."""
        rows, cols = SHAPES[name]
        n = blobs.shape[0]

        def part(p):
            a, b = LAYOUT[name, p]
            return blobs[:, a:b].contiguous()

        codes = self.code_pairs.index_select(0, part("packed").view(-1).int())
        codes = codes.view(torch.bfloat16).view(n, rows, cols // GROUP, GROUP)
        scale = self.scales.index_select(0, part("block_scale").view(-1).int()).view(n, rows, cols // GROUP, 1)
        scale = scale * part("global_scale").view(torch.float32).view(n, 1, 1, 1)
        return (codes * scale.to(torch.bfloat16)).view(n, rows, cols)


class OffloadedExperts(nn.Module):
    """Drop-in for transformers' Zonos3SmallExperts: same inputs, same sum, no parameters."""

    store = None        # set once by the runner, before the first forward
    _next_layer = 1     # layer 0 is dense; the decoder builds its layers in order

    def __init__(self, config):
        super().__init__()
        self._is_hf_initialized = True      # no parameters here for from_pretrained to initialise
        self.layer = OffloadedExperts._next_layer
        OffloadedExperts._next_layer += 1

    def forward(self, hidden_states, top_k_index, top_k_weights):
        store = self.store
        tokens, k = top_k_index.shape
        x = hidden_states.to(torch.bfloat16)
        if tokens == 1:     # a decode step: no grouping, and few enough ops to matter at 47 layers a frame
            blobs = store.gather(self.layer, top_k_index[0].tolist(), keep=True)
            h = store.weight(blobs, "w13") @ x[0]
            y = store.weight(blobs, "w2") @ (nn.functional.silu(h[:, 1::2]) * h[:, 0::2])[..., None]
            return (top_k_weights[0, :, None] * y[..., 0]).sum(0, keepdim=True).to(hidden_states.dtype)
        # (token, expert) pairs sorted by expert, then grouped so experts with similar load share a batch
        expert, order = top_k_index.reshape(-1).sort(stable=True)
        token = order // k
        ids, counts = torch.stack(torch.unique_consecutive(expert, return_counts=True)).tolist()
        starts, at = [], 0
        for c in counts:
            starts.append(at)
            at += c
        by_load = sorted(range(len(ids)), key=lambda i: counts[i])
        # one row per pair, then a sum in router order: index_add_ on CUDA is not reproducible. The extra
        # last row takes the padding.
        outputs = x.new_zeros(tokens * k + 1, LATENT)
        for g in range(0, len(ids), store.group_size):
            group = by_load[g : g + store.group_size]
            blobs = store.gather(self.layer, [ids[i] for i in group], keep=False)
            width = max(counts[i] for i in group)
            start = torch.tensor([starts[i] for i in group], device=x.device)[:, None]
            count = torch.tensor([counts[i] for i in group], device=x.device)[:, None]
            offset = torch.arange(width, device=x.device)[None]
            valid = offset < count
            pair = start + offset.minimum(count - 1)        # [experts, width], padded with a repeat
            h = torch.bmm(x[token[pair]], store.weight(blobs, "w13").transpose(1, 2))
            y = torch.bmm(nn.functional.silu(h[..., 1::2]) * h[..., 0::2], store.weight(blobs, "w2").transpose(1, 2))
            outputs[torch.where(valid, order[pair], tokens * k).view(-1)] = y.view(-1, LATENT)
        outputs = outputs[:-1].view(tokens, k, LATENT)
        return (top_k_weights[..., None] * outputs).sum(1).to(hidden_states.dtype)
