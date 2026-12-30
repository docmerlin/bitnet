"""Regression tests for bugs and inefficiencies found in the repository audit."""

from __future__ import annotations

import math

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
import mlx.nn as mx_nn

from blt.config import TernaryBLTConfig
from blt.mlx_data import ByteCorpus
from blt.mlx_entropy_model import MLXByteEntropyModel
from blt.mlx_layers import MLXTernaryCrossAttention
from blt.mlx_model import MLXTernaryBLTModel
from blt.mlx_patching import patch_membership_mask
from blt.mlx_train import BLTCMUD
from blt.mlx_train_entropy import train_entropy_model
from blt.teacher_cache import TeacherCacheWriter
from data.presets import parse_mixture
from mlx_model import (
    MLXAttnResStream,
    MLXBitNet,
    MLXBitNetConfig,
    MLXDepthAttnMix,
    MLXEngram,
    MLXEngramInferenceCache,
    MLXLoopHyperConnection,
    _safe_norm,
)
from mlx_optim import CMUD as MLXCMUD, cautious_mask as mlx_cautious_mask
from mlx_train import load_checkpoint as mlx_load_checkpoint, save_checkpoint as mlx_save_checkpoint
from tokenizer.hierarchical_tokenizer import HierarchicalTokenizer
from training.token_progress import loop_count_for_progress


def test_attn_res_stream_preserves_seed_when_depth_divisible_by_group_size() -> None:
    d = 16
    mx_seed = mx.full((1, 2, d), 10.0)
    cfg = MLXBitNetConfig(hidden_size=d, num_attention_heads=2, intermediate_size=32, use_engram=False)
    mx_a, mx_m = MLXDepthAttnMix(d, config=cfg), MLXDepthAttnMix(d, config=cfg)
    mx_stream = MLXAttnResStream.start(mx_seed, group_size=1, attn_mix=mx_a, mlp_mix=mx_m)
    for i in range(4):
        _ = mx_stream.mix_attn()
        mx_stream.add_sublayer(mx.full(mx_seed.shape, 1e-4 * (i + 1)))
        _ = mx_stream.mix_mlp()
        mx_stream.add_sublayer(mx.full(mx_seed.shape, 1e-4 * (i + 1)))
        mx_stream.close_layer()
    assert mx_stream.partial is None
    mx_out = mx_stream.hidden()
    mx.eval(mx_out)
    assert float(mx.mean(mx_out).item()) > 1.0


def test_cautious_mask_does_not_amplify_sparse_embedding_updates() -> None:
    # 1000 rows, only 4 active (non-zero grad), half agreeing in sign.
    grad = np.zeros((1000, 16), dtype=np.float32)
    grad[:2] = 1.0
    grad[2:4] = -1.0
    mx_out = mlx_cautious_mask(mx.ones((1000, 16)), mx.array(grad))
    mx.eval(mx_out)
    # Active coords = 64, aligned = 32 -> scale should be 2.0, NOT 16000/32 = 500.0.
    assert np.allclose(np.array(mx_out[:2]), 2.0, atol=1e-5)
    assert float(mx.max(mx.abs(mx_out[2:])).item()) == 0.0


def test_loop_hc_breaks_symmetry_and_alpha_does_not_scale_bias() -> None:
    mx_cfg = MLXBitNetConfig(hidden_size=16, num_attention_heads=2, intermediate_size=32, use_engram=False)
    mx_hc = MLXLoopHyperConnection(mx_cfg)
    mx_hc.alpha_res = mx.array([0.0])
    mx_y = mx_hc.expand(mx.random.normal((1, 2, 16)))
    _, _, mx_h_res = mx_hc.project_in(mx_y)
    mx.eval(mx_h_res)
    # With alpha_res == 0, h_res must equal sigmoid(w_res.bias) (> 0.9), NOT sigmoid(0) = 0.5.
    assert float(mx.min(mx_h_res).item()) > 0.9


def test_loop_count_for_progress_start_equals_end() -> None:
    assert loop_count_for_progress(1.0, min_loops=1, max_loops=4, curriculum_ratio=1.0, curriculum_start_ratio=1.0) == 4


def test_hierarchical_tokenizer_preserves_eos_and_handles_oov() -> None:
    tok = HierarchicalTokenizer(max_patch_size=8, vocab_size_target=512)
    ids = tok.encode("hello world " * 50, max_length=16, add_special_tokens=True)
    assert len(ids) == 16
    assert ids[0] == tok.bos_id and ids[-1] == tok.eos_id
    # OOV token ids must not crash decode().
    decoded = tok.decode([tok.bos_id, 999999, -5, ord("A"), tok.eos_id])
    assert decoded == "A"


def test_parse_mixture_rejects_nan_inf_and_empty() -> None:
    for bad in ("", ",,,", "fineweb_edu=nan", "fineweb_edu=inf"):
        with pytest.raises(ValueError):
            parse_mixture(bad)


def test_mlx_rfmoe_checkpoint_resume_and_b1_t1_grad_and_fp16_safe_norm(tmp_path) -> None:
    cfg = MLXBitNetConfig(
        vocab_size=32,
        hidden_size=32,
        num_attention_heads=2,
        intermediate_size=64,
        num_prelude_layers=1,
        num_recurrent_layers=1,
        num_coda_layers=1,
        num_loops=1,
        use_engram=False,
        use_rfmoe=True,
        rfmoe_num_experts=2,
        rfmoe_expert_dim=16,
        rfmoe_rank=4,
        mtp_depth=0,
    )
    model = MLXBitNet(cfg)
    opt = MLXCMUD(mud_learning_rate=1e-3, fallback_learning_rate=3e-4, weight_decay=0.0)
    opt.init(model.trainable_parameters())
    # Forward changes moe.last_gate shape to (E, B*S); checkpoint resume must still work.
    tokens = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    _ = model(tokens)
    mx.eval(model.parameters())
    ckpt = mlx_save_checkpoint(tmp_path, model, opt, cfg, {"step": 1}, "rfmoe")
    restored = MLXBitNet(cfg)
    restored_opt = MLXCMUD(mud_learning_rate=1e-3, fallback_learning_rate=3e-4, weight_decay=0.0)
    restored_opt.init(restored.trainable_parameters())
    mlx_load_checkpoint(ckpt, restored, restored_opt)

    # B=1, T=1 autodiff must not crash on decode-only Metal kernels.
    loss_and_grad = mx_nn.value_and_grad(model, lambda m, x: mx.mean(m(x)))
    loss, grads = loss_and_grad(model, mx.array([[1]], dtype=mx.int32))
    mx.eval(loss, grads)
    assert math.isfinite(float(loss.item()))

    # _safe_norm at zero in float16 must have finite gradients (no 1e-12 underflow to 0).
    grad_fn = mx.grad(lambda z: mx.sum(_safe_norm(z, axis=-1)))
    g = grad_fn(mx.zeros((2, 8), dtype=mx.float16))
    mx.eval(g)
    assert bool(mx.all(mx.isfinite(g)).item())


def test_mlx_engram_kernel_size_1_cache_slice() -> None:
    cfg = MLXBitNetConfig(
        vocab_size=32, hidden_size=16, num_attention_heads=2, intermediate_size=32,
        use_engram=True, engram_layer_ids=(0,), engram_vocab_size=17, engram_kernel_size=1,
    )
    engram = MLXEngram(cfg, 0)
    cache = MLXEngramInferenceCache()
    out = engram.prefill(mx.random.normal((1, 4, 16)), mx.array([[1, 2, 3, 4]]), cache)
    mx.eval(out)
    assert cache.normalized is None


def test_blt_audit_fixes(tmp_path) -> None:
    # 1. local_window=0 rejected.
    with pytest.raises(ValueError, match="local_window"):
        TernaryBLTConfig(local_window=0)

    # 2. ByteCorpus skips 0-byte files instead of raising ValueError on mmap.
    empty_file = tmp_path / "empty.bin"
    empty_file.write_bytes(b"")
    valid_file = tmp_path / "valid.bin"
    valid_file.write_bytes(b"abcdefghijkl")
    corpus = ByteCorpus([empty_file, valid_file], seq_len=4)
    assert len(corpus) == 3

    # 3. train_entropy_model preserves frozen _threshold.
    blt_cfg = TernaryBLTConfig(
        local_dim=16, global_dim=16, decoder_dim=16,
        n_heads_local_encoder=2, n_heads_global=2, n_heads_local_decoder=2, n_heads_cross=2,
        use_hadamard=False,
    )
    ent = MLXByteEntropyModel(blt_cfg, dim=16, num_layers=1, num_heads=2, max_seq_len=16)
    before_thresh = float(ent._threshold.item())
    train_entropy_model(ent, corpus, steps=3, batch_size=2, learning_rate=1e-2, weight_decay=0.5, log_every=0)
    assert float(ent._threshold.item()) == pytest.approx(before_thresh)

    # 4. TeacherCacheWriter does not commit meta.json on exception.
    aborted_dir = tmp_path / "aborted_cache"
    with pytest.raises(RuntimeError):
        with TeacherCacheWriter(
            aborted_dir, num_sequences=4, seq_len=4, max_patches=2, top_k=4, vocab_size=16
        ):
            raise RuntimeError("abort")
    assert not (aborted_dir / "meta.json").exists()

    # 5. output_head excluded from MUD in MLX BLT.
    assert not BLTCMUD._is_mud_parameter("output_head.weight", mx.zeros((260, 16)))
    assert BLTCMUD._is_embedding_parameter("byte_embeddings.weight", mx.zeros((260, 16)))
    assert BLTCMUD._is_embedding_parameter("output_head.weight", mx.zeros((260, 16)))

    # 6. O(B*L*k) forward_patch_slots matches dense masked cross-attention in MLX.
    rng = np.random.default_rng(0)
    mx_cross = MLXTernaryCrossAttention(16, 16, hidden_dim=16, num_heads=4, config=blt_cfg)
    mx_q = mx.array(rng.standard_normal((2, 8, 16)).astype(np.float32))
    mx_kv = mx.array(rng.standard_normal((2, 6, 16)).astype(np.float32))  # P=3, k=2
    pids_np = np.array([[0, 0, 1, 1, 2, 2, -1, -1], [0, 1, 1, 1, 2, 2, 2, -1]], dtype=np.int32)
    mx_pids = mx.array(pids_np)
    mx_valid = mx_pids >= 0
    base_mask = patch_membership_mask(mx.maximum(mx_pids, 0), 3, patches_as_queries=False)
    dense_mask = mx.repeat(base_mask, 2, axis=-1) & mx_valid[..., None]
    mx_dense = mx_cross(mx_q, mx_kv, mask=dense_mask)
    mx_fast = mx_cross.forward_patch_slots(mx_q, mx_kv, mx_pids, num_patches=3, k_slots=2, valid=mx_valid)
    mx.eval(mx_dense, mx_fast)
    assert np.allclose(np.array(mx_fast), np.array(mx_dense), atol=1e-5, rtol=1e-5)


def test_dblock_sigma_data_scale_and_ce_weight() -> None:
    from dblocks.schedule import NoiseSchedule

    sched = NoiseSchedule(sigma_data=0.5)
    # CE weight stays O(1) even at sigma_min (no 62,500x blowup).
    assert sched.ce_weight(sched.sigma_min) == 1.0
    assert sched.ce_weight(sched.sigma_max) == 1.0

    cfg = MLXBitNetConfig(
        vocab_size=32,
        hidden_size=64,
        num_attention_heads=4,
        intermediate_size=128,
        num_prelude_layers=1,
        num_recurrent_layers=1,
        num_coda_layers=1,
        num_loops=1,
        use_engram=False,
        mtp_depth=0,
        train_mode="dblock",
        dblock_sigma_data=0.5,
    )
    model = MLXBitNet(cfg)
    y = model.dblock_clean_embeddings(mx.array([[1, 2, 3, 4]]))
    rms = mx.sqrt(mx.mean(y.astype(mx.float32) ** 2, axis=-1))
    mx.eval(rms)
    assert np.allclose(np.array(rms), 0.5, atol=1e-4)


@pytest.mark.parametrize("in_dim", [64, 128])
def test_metal_ternary_fused_m1_in_dim_64_and_128(in_dim: int) -> None:
    """_TERNARY_FUSED_M1 with XGROUPS > 1 (in_dim in {64, 128}) must not OOB-write xs."""
    from mlx_ternary_kernel import pack_ternary_weight, ternary_fused_linear_m1

    mx.random.seed(11 + in_dim)
    out_dim = 64
    weight = mx.random.normal((out_dim, in_dim))
    x = mx.random.normal((1, 1, in_dim))
    packed, scales, group_size = pack_ternary_weight(weight)
    actual = ternary_fused_linear_m1(
        x, packed, scales, in_dim=in_dim, out_dim=out_dim, group_size=int(group_size),
        prepare=True, hadamard=True,
    )
    # Reference: hadamard -> fp8 roundtrip -> ternary matmul.
    scale_w = mx.maximum(mx.mean(mx.abs(weight), axis=-1, keepdims=True), 1e-8)
    w_q = mx.clip(mx.round(weight / scale_w), -1.0, 1.0) * scale_w
    h_x = mx.hadamard_transform(x.astype(mx.float32))
    h_q = mx.from_fp8(mx.to_fp8(h_x), dtype=mx.float32)
    expected = h_q @ w_q.T
    mx.eval(actual, expected)
    rel = float(mx.max(mx.abs(actual - expected)).item()) / max(float(mx.max(mx.abs(expected)).item()), 1e-6)
    assert rel < 1e-3, (in_dim, rel)


@pytest.mark.parametrize("feature_map", ["elu", "favor"])
def test_metal_path_decode_long_chunk_no_lf_race_and_favor_parity(feature_map: str) -> None:
    """Crossing Lp=32 exercises cross-lane lf_cat[Lp] reads and the fixed FAVOR+ kernel."""
    from mlx.utils import tree_flatten
    from mlx_model import MLXPaTHAttention

    mx.random.seed(21)
    cfg = MLXBitNetConfig(
        hidden_size=64, num_attention_heads=2, path_window_size=40,
        infini_feature_map=feature_map, use_engram=False,
    )
    fused = MLXPaTHAttention(cfg)
    fused.memory_gate = mx.random.normal((2,))
    ref = MLXPaTHAttention(cfg)
    ref.load_weights(list(tree_flatten(fused.parameters())))
    ref.fused_decode = False
    c_f, c_r = fused.new_inference_cache(1), ref.new_inference_cache(1)
    for step in range(36):
        x = mx.random.normal((1, 1, 64))
        out_f = fused.incremental(x, c_f, True)
        out_r = ref.incremental(x, c_r, True)
        mx.eval(out_f, out_r)
        rel = float(mx.max(mx.abs(out_f - out_r)).item()) / max(float(mx.max(mx.abs(out_r)).item()), 1e-6)
        assert rel < 2e-3, (feature_map, step, rel)


def test_metal_depth_mix_n_exceeds_threads() -> None:
    """_DEPTH_MIX must initialize logits[THREADS..N] when N >= THREADS (e.g., D=32, N=36)."""
    from mlx_decode_kernels import depth_attn_mix_m1

    mx.random.seed(5)
    n, d = 36, 32
    completed = mx.random.normal((n, d))
    partial = mx.random.normal((1, 1, d))
    nw = mx.random.uniform(0.5, 1.5, (d,))
    pw = mx.random.normal((1, d)) * 0.2
    actual = depth_attn_mix_m1(completed, partial, nw, pw, 1e-5)

    mix = MLXDepthAttnMix(d, config=MLXBitNetConfig(hidden_size=d, num_attention_heads=2, use_engram=False))
    mix.norm.weight = nw
    mix.proj.weight = pw
    expected = mix([completed[i : i + 1].reshape(1, 1, d) for i in range(n)], partial)
    mx.eval(actual, expected)
    assert bool(mx.allclose(actual, expected, atol=1e-4, rtol=1e-4).item())


def test_cmud_excludes_depthwise_conv_and_depth_query_params() -> None:
    assert not MLXCMUD._is_mud_parameter("blocks.0.attn.path_conv_weight", mx.zeros((16, 3)))
    assert not MLXCMUD._is_mud_parameter("blocks.0.attn_res_mix.proj.weight", mx.zeros((1, 16)))
    assert not MLXCMUD._is_mud_parameter("blocks.0.mlp_res_mix.proj.weight", mx.zeros((1, 16)))


def test_mlx_kimi_has_no_unused_sandwich_params_and_loads_legacy_ckpt(tmp_path) -> None:
    from mlx_generate import load_model

    cfg = MLXBitNetConfig(
        vocab_size=32, hidden_size=32, num_attention_heads=2, intermediate_size=64,
        num_prelude_layers=1, num_recurrent_layers=1, num_coda_layers=1, num_loops=1,
        use_engram=False, mtp_depth=0, attn_res_mode="kimi",
    )
    model = MLXBitNet(cfg)
    for b in model.blocks:
        assert b.attn_post is None and b.attn_scale is None
        assert b.mlp_post is None and b.mlp_scale is None

    opt = MLXCMUD(mud_learning_rate=1e-3, fallback_learning_rate=3e-4, weight_decay=0.0)
    opt.init(model.trainable_parameters())
    ckpt = mlx_save_checkpoint(
        tmp_path, model, opt, cfg, {"step": 1, "tokens_processed": 10}, "legacy_kimi",
        training_args={"precision": "bfloat16", "total_tokens": 100, "sequence_length": 16},
    )
    # Inject legacy kimi sandwich & retired keys into the saved safetensors (in float32).
    raw = dict(mx.load(str(ckpt)))
    raw["blocks.0.attn_post.weight"] = mx.ones((32,), dtype=mx.float32)
    raw["blocks.0.attn_scale"] = mx.array([0.1], dtype=mx.float32)
    raw["blocks.0.up.weight_mix_value"] = mx.array([1.0], dtype=mx.float32)
    mx.save_safetensors(str(ckpt), raw)

    # Both mlx_train.load_checkpoint and mlx_generate.load_model must load cleanly
    # and load_model must cast fp32 weights to the requested bfloat16 dtype.
    restored = MLXBitNet(cfg)
    restored_opt = MLXCMUD(mud_learning_rate=1e-3, fallback_learning_rate=3e-4, weight_decay=0.0)
    restored_opt.init(restored.trainable_parameters())
    mlx_load_checkpoint(ckpt, restored, restored_opt)

    gen_model, _ = load_model(ckpt, pin_weights=False, compile_step=False)
    assert gen_model.embedding.weight.dtype == mx.bfloat16


def test_mlx_reset_memory_false_persists_and_skip_first_prelude_attn_dblock() -> None:
    cfg = MLXBitNetConfig(
        vocab_size=32, hidden_size=32, num_attention_heads=2, intermediate_size=64,
        num_prelude_layers=1, num_recurrent_layers=1, num_coda_layers=1, num_loops=1,
        block_size=2, path_window_size=4, use_engram=False, mtp_depth=0,
    )
    model = MLXBitNet(cfg)
    model.reset_memory(1)
    tokens = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    _ = model(tokens, reset_memory=False)
    mx.eval(model.blocks[0].attn.memory_initialized)
    assert bool(model.blocks[0].attn.memory_initialized.item())

    # skip_first_prelude_attn=True must not crash dblock_commit_group or enable_compiled_inference.
    d_cfg = MLXBitNetConfig(
        vocab_size=32, hidden_size=32, num_attention_heads=2, intermediate_size=64,
        num_prelude_layers=1, num_recurrent_layers=2, num_coda_layers=1, num_loops=1,
        use_engram=False, mtp_depth=0, train_mode="dblock", dblock_blocks=2,
        skip_first_prelude_attn=True,
    )
    d_model = MLXBitNet(d_cfg)
    d_model.eval()
    conds = [d_model.dblock_decode_cond(mx.array([0.5]), b) for b in range(2)]
    assert d_model.dblock_commit_group([0, 1], conds) is None  # clean None, no AttributeError


def test_mlx_evaluate_dblock_deterministic_and_preserves_global_rng() -> None:
    from mlx_train import evaluate_dblock

    cfg = MLXBitNetConfig(
        vocab_size=32, hidden_size=16, num_attention_heads=2, intermediate_size=32,
        num_prelude_layers=1, num_recurrent_layers=2, num_coda_layers=1, num_loops=1,
        use_engram=False, mtp_depth=0, train_mode="dblock", dblock_blocks=2,
    )
    model = MLXBitNet(cfg)
    tokens = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    targets = mx.array([[2, 3, 4, 5]], dtype=mx.int32)
    segs = mx.zeros((1, 4), dtype=mx.int32)
    batches = [(tokens, targets, segs, segs)]

    mx.random.seed(99)
    expected_draw = mx.random.normal((4,))
    mx.eval(expected_draw)

    mx.random.seed(99)
    m1 = evaluate_dblock(model, batches)
    m2 = evaluate_dblock(model, batches)
    after_draw = mx.random.normal((4,))
    mx.eval(after_draw)
    assert m1 == m2
    assert bool(mx.array_equal(expected_draw, after_draw).item())


def test_mlx_rfmoe_aux_losses_layer_range_ignores_idle_blocks() -> None:
    cfg = MLXBitNetConfig(
        vocab_size=32, hidden_size=16, num_attention_heads=2, intermediate_size=32,
        num_prelude_layers=1, num_recurrent_layers=2, num_coda_layers=1, num_loops=1,
        use_engram=False, use_rfmoe=True, rfmoe_num_experts=2, rfmoe_expert_dim=8, rfmoe_rank=4,
        mtp_depth=0, train_mode="dblock", dblock_blocks=2,
    )
    model = MLXBitNet(cfg)
    # Poison block 3's moe stats; querying layer_range=(0, 2) must ignore blocks[2:4].
    model.blocks[3].moe.last_usage = mx.full((2,), 100.0)
    d_slice, _, _, _ = model.rfmoe_aux_losses(1.0, 0.1, layer_range=(0, 2))
    d_all, _, _, _ = model.rfmoe_aux_losses(1.0, 0.1)
    mx.eval(d_slice, d_all)
    assert float(d_slice.item()) < 1.0
    assert float(d_all.item()) > 50.0


def test_data_streams_defensive_state_dict_and_prefetch_close() -> None:
    from data.streams import PackedSequenceStream, PrefetchStream

    class _DummyText:
        def __init__(self):
            self.n = 0

        def __iter__(self):
            return self

        def __next__(self):
            self.n += 1
            return "abcdef"

        def state_dict(self):
            return {"n": self.n}

        def load_state_dict(self, s):
            self.n = s["n"]

    class _Tok:
        def encode(self, text, max_length=None, add_special_tokens=True):
            return [ord(c) for c in text]

    packed = PackedSequenceStream(_DummyText(), _Tok(), sequence_length=4, max_document_tokens=8)
    _ = next(packed)
    snap = packed.state_dict()
    snap_buf_before = list(snap["buffer"])
    _ = next(packed)
    assert snap["buffer"] == snap_buf_before

    # PrefetchStream.close() stops the background thread cleanly even on an infinite iterator.
    def infinite():
        i = 0
        while True:
            yield i
            i += 1

    ps = PrefetchStream(infinite(), buffer_size=1)
    assert next(ps) == 0
    ps.close()
    ps._thread.join(timeout=2.0)
    assert not ps._thread.is_alive()


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_blt_mlx_uniform_spans_zeroes_empty_patches_in_low_precision(dtype) -> None:
    cfg = TernaryBLTConfig(
        local_dim=16, global_dim=16, decoder_dim=16,
        n_heads_local_encoder=2, n_heads_global=2, n_heads_local_decoder=2, n_heads_cross=2,
        use_hadamard=False,
    )
    cross = MLXTernaryCrossAttention(16, 16, hidden_dim=16, num_heads=2, config=cfg)
    cross.set_dtype(dtype)
    q = mx.zeros((1, 2, 16), dtype=dtype)
    kv = mx.random.normal((1, 8, 16)).astype(dtype)
    # Second patch is empty (length 0): must produce exact 0, never NaN.
    out = cross.forward_uniform_spans(q, kv, mx.array([[4, 0]], dtype=mx.int32), span_size=4)
    mx.eval(out)
    assert bool(mx.all(mx.isfinite(out)).item())
    assert float(mx.max(mx.abs(out[:, 1])).item()) == 0.0


def test_blt_mlx_trainer_rejects_bitnet_global_with_padded_patches(tmp_path) -> None:
    from blt.mlx_global import MLXBitNetGlobalTransformer
    from blt.mlx_train import MLXBLTTrainer, TrainingConfig
    from blt.teacher_cache import TeacherCache

    cfg = TernaryBLTConfig(
        local_dim=16, global_dim=16, decoder_dim=16,
        n_layers_local_encoder=1, n_layers_global=1, n_layers_local_decoder=1,
        n_heads_local_encoder=2, n_heads_global=2, n_heads_local_decoder=2, n_heads_cross=2,
        use_hadamard=False,
    )
    global_net = MLXBitNetGlobalTransformer(cfg)
    model = MLXTernaryBLTModel(cfg, global_transformer=global_net)
    corpus_file = tmp_path / "c.bin"
    corpus_file.write_bytes(b"hello world " * 20)
    corpus = ByteCorpus([corpus_file], seq_len=8)
    patcher = MLXByteEntropyModel(cfg, dim=16, num_layers=1, num_heads=2, max_seq_len=16)

    # Entropy patcher with patch_bucket=0 and batch_size > 1 still produces zero-padded patches.
    with pytest.raises(ValueError, match="cannot take padded patches"):
        MLXBLTTrainer(
            model, corpus,
            TrainingConfig(batch_size=2, patch_bucket=0, logits_kl=0.0, patches_per_sequence=None),
            patcher=patcher,
        )

    # Padded TeacherCache must also be rejected unless patches_per_sequence is set.
    cache_dir = tmp_path / "tcache"
    with TeacherCacheWriter(
        cache_dir, num_sequences=2, seq_len=8, max_patches=4, top_k=4, vocab_size=cfg.vocab_size
    ) as writer:
        writer.add(
            tokens=np.ones((2, 8), dtype=np.int32) * 65,
            mask=np.ones((2, 8), dtype=bool),
            patch_lengths=np.array([[4, 4, 0, 0], [3, 5, 0, 0]], dtype=np.int32),
            logits=np.zeros((2, 8, cfg.vocab_size), dtype=np.float32),
        )
    cache = TeacherCache(cache_dir)
    with pytest.raises(ValueError, match="cannot take padded patches"):
        MLXBLTTrainer(
            model, cache,
            TrainingConfig(batch_size=1, patch_bucket=0, patches_per_sequence=None),
        )


def test_blt_generate_lazy_extend_matches_ar() -> None:
    from blt.mlx_generate import generate as mlx_blt_generate

    mx.random.seed(0)
    cfg = TernaryBLTConfig(
        local_dim=16, global_dim=16, decoder_dim=16,
        n_layers_local_encoder=1, n_layers_global=1, n_layers_local_decoder=1,
        n_heads_local_encoder=2, n_heads_global=2, n_heads_local_decoder=2, n_heads_cross=2,
        patch_size=3, use_hadamard=False,
    )
    mx_model = MLXTernaryBLTModel(cfg)
    mx_prompt = mx.array([[cfg.bos_id, 65, 66, 67]], dtype=mx.int32)
    mx_ar, _ = mlx_blt_generate(mx_model, mx_prompt, max_new_bytes=6, speculation_window=0)
    mx_spec, _ = mlx_blt_generate(mx_model, mx_prompt, max_new_bytes=6, speculation_window=3)
    assert mx.array_equal(mx_ar, mx_spec).item()


def test_hierarchical_tokenizer_unbounded_encode_over_8192() -> None:
    tok = HierarchicalTokenizer(max_patch_size=8, vocab_size_target=512)
    long_text = "abc def ghi jkl " * 1500
    full_ids = tok.encode(long_text, max_length=None)
    assert len(full_ids) > 8192
