"""The offloaded NVFP4 experts must equal a plain loop over dequantized experts."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")
if not torch.cuda.is_available():
    pytest.skip("needs CUDA (pinned RAM + GPU cache)", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _zonos3_small_experts as Z  # noqa: E402

EXPERTS, LAYERS, K = 40, 3, 8


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    """Random NVFP4 tensors for two MoE layers, and the same weights dequantized the slow way."""
    g = torch.Generator().manual_seed(0)
    values = torch.tensor([*Z.MAGNITUDES, *(-m for m in Z.MAGNITUDES)])
    tensors, dense = {}, {}
    for layer in range(1, LAYERS):
        for name, (rows, cols) in Z.SHAPES.items():
            packed = torch.randint(0, 256, (EXPERTS, rows, cols // 2), generator=g, dtype=torch.uint8)
            scale = (torch.rand(EXPERTS, rows, cols // 16, generator=g) * 8 + 0.5).to(torch.float8_e4m3fn)
            glob = torch.rand(EXPERTS, generator=g) * 1e-3 + 1e-3
            key = f"l{layer}.{name}"
            tensors |= {f"{key}.packed": packed, f"{key}.block_scale": scale, f"{key}.global_scale": glob}
            codes = torch.stack((packed & 15, packed >> 4), -1).flatten(-2).long()
            dense[layer, name] = (values[codes] * scale.float().repeat_interleave(16, -1) * glob[:, None, None]).cuda()
    path = tmp_path_factory.mktemp("z3s") / "experts.safetensors"
    safetensors_torch.save_file(tensors, path)
    return path, dense


@pytest.mark.parametrize("tokens", [1, 7, 90])
def test_matches_dense_experts_through_evictions(weights, tokens):
    path, dense = weights
    store = Z.ExpertStore(path, LAYERS, EXPERTS, cache_gb=EXPERTS * Z.BLOB / 1024 ** 3 + 1e-6, group_size=16)
    g = torch.Generator().manual_seed(tokens)
    for step in range(12):      # two layers share a one-layer cache, so entries keep getting evicted
        layer = 1 + step % 2
        x = torch.randn(tokens, Z.LATENT, generator=g).cuda().to(torch.bfloat16)
        idx = torch.stack([torch.randperm(EXPERTS, generator=g)[:K] for _ in range(tokens)]).cuda()
        w = torch.rand(tokens, K, generator=g).softmax(-1).cuda()
        want = torch.zeros(tokens, Z.LATENT, device="cuda")
        for t in range(tokens):
            for j in range(K):
                h = dense[layer, "w13"][idx[t, j]] @ x[t].float()
                y = dense[layer, "w2"][idx[t, j]] @ (torch.nn.functional.silu(h[1::2]) * h[0::2])
                want[t] += w[t, j] * y
        module = Z.OffloadedExperts(None)
        module.store, module.layer = store, layer
        got = module(x, idx, w).float()
        assert (got - want).norm() / want.norm() < 0.02      # bf16 rounding only
    assert store.misses > 0
