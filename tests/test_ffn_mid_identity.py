"""The FFN mid must be an identity in the forward pass, not just in storage.

The raw weight being eye(N) proves nothing: these are ternary layers, and the
per-output-channel scale is mean(|row|). A plain eye(N) row is one 1 and N-1
zeros, so the scale is 1/N and the *quantised* weight -- the one the matmul
actually uses -- is eye(N)/N. That is a 1/1024 attenuator, not a pass-through.
"""

from __future__ import annotations

import pytest
import torch

mx = pytest.importorskip("mlx.core")

from blt.config import TernaryBLTConfig
from blt.layers.transformer_block import TernaryMLP
from blt.mlx_layers import MLXTernaryMLP
from mlx_model import MLXBitNetConfig, MLXHybridBlock


def _blt_config(*, use_hadamard: bool = True) -> TernaryBLTConfig:
    return TernaryBLTConfig(
        local_dim=64, global_dim=64, decoder_dim=64, patch_size=4,
        n_heads_local_encoder=4, n_heads_global=4, n_heads_local_decoder=4, n_heads_cross=4,
        use_hadamard=use_hadamard,
    )


@pytest.mark.parametrize("use_hadamard", [False, True])
def test_mlx_blt_mid_quantises_to_the_identity(use_hadamard: bool) -> None:
    mlp = MLXTernaryMLP(64, 4.0, config=_blt_config(use_hadamard=use_hadamard))
    mx.eval(mlp.parameters())
    x = mx.random.normal((2, 8, mlp.hidden_dim))
    out = mlp.mid_proj(x)
    mx.eval(x, out)
    assert bool(mx.allclose(out, x, atol=1e-4, rtol=1e-4))


@pytest.mark.parametrize("use_hadamard", [False, True])
def test_torch_blt_mid_quantises_to_the_identity(use_hadamard: bool) -> None:
    mlp = TernaryMLP(64, 4.0, config=_blt_config(use_hadamard=use_hadamard))
    x = torch.randn(2, 8, mlp.hidden_dim)
    with torch.no_grad():
        out = mlp.mid_proj(x)
    assert torch.allclose(out, x, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("use_hadamard", [False, True])
def test_bitnet_mid_quantises_to_the_identity(use_hadamard: bool) -> None:
    config = MLXBitNetConfig(
        vocab_size=256, hidden_size=64, num_attention_heads=4, intermediate_size=128,
        num_prelude_layers=1, num_recurrent_layers=1, num_coda_layers=1, num_loops=1,
        use_engram=False, use_hadamard=use_hadamard, mtp_depth=0,
    )
    block = MLXHybridBlock(config, 1)
    mx.eval(block.parameters())
    x = mx.random.normal((2, 8, config.intermediate_size))
    out = block.mid(x)
    mx.eval(x, out)
    # MLXBitNet applies FP8 activation quantization in prepare_input, so tolerance reflects FP8 e4m3 rounding.
    assert bool(mx.allclose(out, x, atol=0.25, rtol=0.15))


def test_a_signal_passes_through_the_mid_unattenuated() -> None:
    # The property the identity init exists to provide: a cold-start mid behaves
    # like the classic two-matrix SwiGLU path (exact x -> x, not x -> H x).
    mlp = MLXTernaryMLP(64, 4.0, config=_blt_config(use_hadamard=True))
    mx.eval(mlp.parameters())
    x = mx.random.normal((2, 32, mlp.hidden_dim))
    out = mlp.mid_proj(x)
    mx.eval(x, out)
    assert float(mx.std(out)) / float(mx.std(x)) > 0.99
    assert float(mx.max(mx.abs(out - x))) < 1e-4


@pytest.mark.parametrize("use_hadamard", [False, True])
def test_rfmoe_expert_mids_quantise_to_the_identity(use_hadamard: bool) -> None:
    # Same square mid, same trap: the experts had the identical bug.
    import torch as _torch
    from config import TernaryConfig
    from layers.rfmoe import RFMoEExpert
    from mlx_model import MLXRFMoEExpert

    torch_config = TernaryConfig(
        hidden_size=32, num_attention_heads=4, head_dim=8,
        use_hadamard=use_hadamard, use_rfmoe=True, rfmoe_expert_dim=16, rfmoe_rank=4,
    )
    expert = RFMoEExpert(32, expert_dim=16, rank=4, config=torch_config)
    x_t = _torch.randn(2, 8, 16)
    with _torch.no_grad():
        out_t = expert.w_mid(x_t)
    assert _torch.allclose(out_t, x_t, atol=1e-4, rtol=1e-4)

    mlx_config = MLXBitNetConfig(
        vocab_size=256, hidden_size=32, num_attention_heads=4, intermediate_size=64,
        num_prelude_layers=1, num_recurrent_layers=1, num_coda_layers=1, num_loops=1,
        use_engram=False, use_hadamard=use_hadamard, mtp_depth=0, use_rfmoe=True, rfmoe_expert_dim=16, rfmoe_rank=4,
    )
    mlx_expert = MLXRFMoEExpert(mlx_config, expert_dim=16, rank=4)
    mx.eval(mlx_expert.parameters())
    x_m = mx.random.normal((2, 8, 16))
    out_m = mlx_expert.w_mid(x_m)
    mx.eval(x_m, out_m)
    assert bool(mx.allclose(out_m, x_m, atol=0.25, rtol=0.15))


@pytest.mark.parametrize("use_hadamard", [False, True])
def test_torch_dense_bitnet_ffn_mid_quantises_to_the_identity(use_hadamard: bool) -> None:
    # The site the first pass missed: it is named ffn_mid, not mid or mid_proj.
    from config import TernaryConfig
    from layers.hybrid_block import HybridTransformerBlock

    config = TernaryConfig(
        hidden_size=64, num_attention_heads=4, head_dim=16, intermediate_size=128,
        use_hadamard=use_hadamard,
    )
    block = HybridTransformerBlock(config, 0)
    x = torch.randn(2, 8, 128)
    with torch.no_grad():
        out = block.ffn_mid(x)
    assert torch.allclose(out, x, atol=1e-4, rtol=1e-4)
