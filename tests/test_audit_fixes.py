"""Regression tests for bugs and inefficiencies found in the repository audit."""

from __future__ import annotations

import math
from dataclasses import asdict

import numpy as np
import pytest
import torch

mx = pytest.importorskip("mlx.core")
import mlx.nn as mx_nn

from blt.config import TernaryBLTConfig
from blt.layers.cross_attention import TernaryCrossAttention
from blt.losses import DistillationLossWeights, compute_blt_distillation_loss
from blt.mlx_data import ByteCorpus
from blt.mlx_entropy_model import MLXByteEntropyModel
from blt.mlx_layers import MLXTernaryCrossAttention
from blt.mlx_model import MLXTernaryBLTModel
from blt.mlx_train import BLTCMUD
from blt.mlx_train_entropy import train_entropy_model
from blt.model import TernaryBLTModel, TernaryBLTOutput
from blt.patching.teacher_patcher import build_uniform_patch_lengths, patch_membership_mask
from blt.teacher_cache import TeacherCacheMeta, TeacherCacheWriter
from config import TernaryConfig
from data.presets import parse_mixture
from layers.attn_res import AttnResStream, DepthAttnMix
from layers.infini_attention import InfiniAttention
from layers.loop_mhc import LoopHyperConnection
from layers.rfmoe import RFMoE
from mlx_convert import convert_pytorch_checkpoint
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
from model import BitNetDeep
from optim import build_cmud, cautious_mask as torch_cautious_mask, split_parameters_for_cmud
from tokenizer.hierarchical_tokenizer import HierarchicalTokenizer
from training.losses import language_modeling_loss
from training.schedules import loop_count_for_progress
from utils import causal_window_attention_bias, combine_attention_bias


def test_attn_res_stream_preserves_seed_when_depth_divisible_by_group_size() -> None:
    d = 16
    seed = torch.full((1, 2, d), 10.0)
    mix_a, mix_m = DepthAttnMix(d), DepthAttnMix(d)
    stream = AttnResStream.start(seed, group_size=1, attn_mix=mix_a, mlp_mix=mix_m)
    for i in range(4):
        _ = stream.mix_attn()
        stream.add_sublayer(torch.full_like(seed, 1e-4 * (i + 1)))
        _ = stream.mix_mlp()
        stream.add_sublayer(torch.full_like(seed, 1e-4 * (i + 1)))
        stream.close_layer()
    assert stream.partial is None
    out = stream.hidden()
    # Must mix seed (~10.0) with closed blocks, not return only the last block delta (~8e-4).
    assert float(out.detach().mean()) > 1.0, f"seed was dropped from AttnResStream.hidden(): {out.detach().mean()}"

    # Same check on the MLX mirror.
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


def test_attn_res_mix_does_not_duplicate_last_completed_block() -> None:
    d = 8
    mix = DepthAttnMix(d)
    seed = torch.zeros(1, 1, d)
    b1 = torch.ones(1, 1, d) * 4.0
    stream = AttnResStream(
        completed=[seed, b1],
        partial=None,
        layers_in_block=0,
        group_size=1,
        last_hidden=seed,
        attn_mix=mix,
        mlp_mix=mix,
    )
    # Zero pseudo-query -> uniform average over [seed, b1] = 2.0 (NOT [seed, b1, b1] = 2.667).
    h = stream.mix_attn()
    assert torch.allclose(h, torch.full_like(h, 2.0), atol=1e-5)


def test_cautious_mask_does_not_amplify_sparse_embedding_updates() -> None:
    # 1000 rows, only 4 active (non-zero grad), half agreeing in sign.
    grad = torch.zeros(1000, 16)
    grad[:2] = 1.0
    grad[2:4] = -1.0
    update = torch.ones(1000, 16)
    out = torch_cautious_mask(update, grad)
    # Active coords = 64, aligned = 32 -> scale should be 2.0, NOT 16000/32 = 500.0.
    assert torch.allclose(out[:2], torch.full((2, 16), 2.0))
    assert float(out[2:].abs().max()) == 0.0

    mx_out = mlx_cautious_mask(mx.ones((1000, 16)), mx.array(grad.numpy()))
    mx.eval(mx_out)
    assert np.allclose(np.array(mx_out[:2]), 2.0, atol=1e-5)
    assert float(mx.max(mx.abs(mx_out[2:])).item()) == 0.0


def test_bitnet_init_preserves_zero_attn_res_proj_and_skip_first_prelude_attn() -> None:
    cfg = TernaryConfig(
        vocab_size=64,
        hidden_size=32,
        num_attention_heads=4,
        head_dim=8,
        intermediate_size=64,
        num_prelude_layers=1,
        num_recurrent_layers=1,
        num_coda_layers=1,
        num_loops=2,
        block_size=2,
        path_window_size=4,
        infini_memory_dim=8,
        use_engram=False,
        use_hadamard=False,
        attn_res_mode="kimi",
        skip_first_prelude_attn=True,
    )
    model = BitNetDeep(cfg)
    for layer in model.layers:
        assert float(layer.attn_res_mix.proj.weight.detach().abs().max()) == 0.0
        assert float(layer.mlp_res_mix.proj.weight.detach().abs().max()) == 0.0
    model.gradient_checkpointing = True
    ids = torch.randint(0, 64, (2, 4))
    logits = model(ids)
    logits.sum().backward()
    assert torch.isfinite(logits).all()


def test_loop_hc_breaks_symmetry_and_alpha_does_not_scale_bias() -> None:
    hc = LoopHyperConnection(hidden_size=16)
    with torch.no_grad():
        hc.alpha_res.fill_(0.0)
    y = hc.expand(torch.randn(1, 2, 16))
    _, _, _, h_res = hc.project_in(y)
    # With alpha_res == 0, h_res must equal sigmoid(w_res.bias) (> 0.9), NOT sigmoid(0) = 0.5.
    assert torch.all(h_res > 0.9)
    # Biases across the 4 streams must be distinct to prevent 4-stream symmetry collapse.
    assert len(set(round(float(v), 5) for v in hc.w_post.bias.tolist())) == 4

    mx_cfg = MLXBitNetConfig(hidden_size=16, num_attention_heads=2, intermediate_size=32, use_engram=False)
    mx_hc = MLXLoopHyperConnection(mx_cfg)
    mx_hc.alpha_res = mx.array([0.0])
    mx_y = mx_hc.expand(mx.random.normal((1, 2, 16)))
    _, _, mx_h_res = mx_hc.project_in(mx_y)
    mx.eval(mx_h_res)
    assert float(mx.min(mx_h_res).item()) > 0.9


def test_infini_attention_seq_len_1_and_4d_bool_mask_and_window_zero() -> None:
    cfg = TernaryConfig(
        hidden_size=32,
        num_attention_heads=4,
        head_dim=8,
        block_size=1,
        path_window_size=4,
        infini_memory_dim=8,
        use_hadamard=False,
    )
    attn = InfiniAttention(cfg)
    out = attn(torch.randn(1, 1, 32))
    assert out.shape == (1, 1, 32) and torch.isfinite(out).all()

    mask_4d = torch.ones(2, 1, 4, 4, dtype=torch.bool)
    bias, valid = combine_attention_bias(
        mask_4d, base_bias=None, batch_size=2, q_len=4, k_len=4, dtype=torch.float32, device=torch.device("cpu")
    )
    assert bias.shape == (2, 1, 4, 4) and valid.all()

    # window=0 must NOT mask out the diagonal / cause uniform bidirectional leakage.
    win0 = causal_window_attention_bias(4, 0, dtype=torch.float32, device=torch.device("cpu"))
    assert float(win0[0, 0, 0, 0]) == 0.0
    assert float(win0[0, 0, 0, 3]) < -1e30


def test_rfmoe_checkpoint_recompute_does_not_double_update_ema() -> None:
    torch.manual_seed(0)
    cfg = TernaryConfig(
        vocab_size=32,
        hidden_size=16,
        num_attention_heads=2,
        head_dim=8,
        intermediate_size=32,
        num_prelude_layers=0,
        num_recurrent_layers=1,
        num_coda_layers=0,
        num_loops=1,
        block_size=1,
        path_window_size=4,
        infini_memory_dim=8,
        use_engram=False,
        use_hadamard=False,
        use_rfmoe=True,
        rfmoe_num_experts=4,
        rfmoe_expert_dim=8,
        rfmoe_rank=4,
        rfmoe_theta=0.0,
    )
    model = BitNetDeep(cfg)
    model.gradient_checkpointing = True
    moe = model.layers[0].moe
    assert isinstance(moe, RFMoE)
    ids = torch.randint(0, 32, (2, 4))
    loss = model(ids).sum()
    ema_after_forward = moe.usage_ema.clone()
    loss.backward()
    assert torch.allclose(moe.usage_ema, ema_after_forward)


def test_language_modeling_loss_fp16_no_overflow() -> None:
    logits = torch.randn(8, 1024, 1024, dtype=torch.float16)
    labels = torch.randint(0, 1024, (8, 1024))
    loss = language_modeling_loss(logits, labels, z_loss_coef=0.0)
    assert torch.isfinite(loss)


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


def test_mlx_convert_supports_default_kimi_and_dyt(tmp_path) -> None:
    for mode, norm_type in (("kimi", "rms"), ("kimi", "dyt")):
        cfg = TernaryConfig(
            vocab_size=32,
            hidden_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            head_dim=4,
            intermediate_size=16,
            block_size=1,
            path_window_size=4,
            infini_memory_dim=4,
            use_hadamard=False,
            use_engram=False,
            attn_res_mode=mode,
            norm_type=norm_type,
        )
        model = BitNetDeep(cfg)
        opt = build_cmud(model, lr=1e-3, fallback_lr=3e-4, weight_decay=0.01, eight_bit=True)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _: 1.0)
        tokens = torch.tensor([[1, 2, 3, 4]])
        model(tokens).sum().backward()
        opt.step()
        sched.step()
        opt_state = opt.state_dict()
        pnames = {id(p): n for n, p in model.named_parameters()}
        for sg, lg in zip(opt_state["param_groups"], opt.param_groups):
            sg["param_names"] = [pnames[id(p)] for p in lg["params"]]
        src = tmp_path / f"src_{mode}_{norm_type}.pt"
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": opt_state,
                "scheduler": sched.state_dict(),
                "trainer_state": {"step": 1, "tokens_processed": 4, "samples_processed": 1, "best_val_loss": 2.0},
                "model_config": asdict(cfg),
                "args": {"total_tokens": 4, "sequence_length": 4, "micro_batch_size": 1, "grad_accumulation_steps": 1,
                         "warmup_steps": 1, "warmup_ratio": 0.0, "cooldown_steps": 0, "cooldown_ratio": 0.0,
                         "min_lr_ratio": 0.1, "learning_rate": 3e-4, "mud_learning_rate": 1e-3},
            },
            src,
        )
        converted = convert_pytorch_checkpoint(src, tmp_path / f"out_{mode}_{norm_type}")
        assert converted.exists()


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

    # 2. build_uniform_patch_lengths handles seq_len=0.
    empty = build_uniform_patch_lengths(2, 0, 4, device=torch.device("cpu"))
    assert empty.shape == (2, 0)

    # 3. compute_blt_distillation_loss handles pad_id=-1 on masked labels.
    logits = torch.randn(1, 4, 8)
    student = TernaryBLTOutput(
        logits=logits,
        patch_lengths=torch.tensor([[4]]),
        patch_ids=torch.zeros(1, 4, dtype=torch.long),
        encoder_hidden=logits,
        encoder_patches=torch.zeros(1, 1, 8),
        global_hidden=torch.zeros(1, 1, 8),
        decoder_hidden=logits,
    )
    loss, _ = compute_blt_distillation_loss(
        student,
        None,
        labels=torch.tensor([[1, 2, -1, -1]]),
        attention_mask=torch.tensor([[1, 1, 0, 0]]),
        weights=DistillationLossWeights(hard_ce=1.0, logits_kl=0.0, encoder_patch_mse=0.0, global_patch_mse=0.0, decoder_hidden_mse=0.0),
        temperature=1.0,
    )
    assert torch.isfinite(loss)

    # 4. ByteCorpus skips 0-byte files instead of raising ValueError on mmap.
    empty_file = tmp_path / "empty.bin"
    empty_file.write_bytes(b"")
    valid_file = tmp_path / "valid.bin"
    valid_file.write_bytes(b"abcdefghijkl")
    corpus = ByteCorpus([empty_file, valid_file], seq_len=4)
    assert len(corpus) == 3

    # 5. train_entropy_model preserves frozen _threshold.
    blt_cfg = TernaryBLTConfig(
        local_dim=16, global_dim=16, decoder_dim=16,
        n_heads_local_encoder=2, n_heads_global=2, n_heads_local_decoder=2, n_heads_cross=2,
        use_hadamard=False,
    )
    ent = MLXByteEntropyModel(blt_cfg, dim=16, num_layers=1, num_heads=2, max_seq_len=16)
    before_thresh = float(ent._threshold.item())
    train_entropy_model(ent, corpus, steps=3, batch_size=2, learning_rate=1e-2, weight_decay=0.5, log_every=0)
    assert float(ent._threshold.item()) == pytest.approx(before_thresh)

    # 6. TeacherCacheWriter does not commit meta.json on exception.
    aborted_dir = tmp_path / "aborted_cache"
    with pytest.raises(RuntimeError):
        with TeacherCacheWriter(
            aborted_dir, num_sequences=4, seq_len=4, max_patches=2, top_k=4, vocab_size=16
        ):
            raise RuntimeError("abort")
    assert not (aborted_dir / "meta.json").exists()

    # 7. output_head excluded from MUD in both PyTorch and MLX BLT.
    torch_blt = TernaryBLTModel(blt_cfg)
    mud_params, fallback_params = split_parameters_for_cmud(torch_blt)
    assert id(torch_blt.output_head.weight) in {id(p) for p in fallback_params}
    assert id(torch_blt.output_head.weight) not in {id(p) for p in mud_params}
    assert not BLTCMUD._is_mud_parameter("output_head.weight", mx.zeros((260, 16)))
    assert BLTCMUD._is_embedding_parameter("byte_embeddings.weight", mx.zeros((260, 16)))
    assert BLTCMUD._is_embedding_parameter("output_head.weight", mx.zeros((260, 16)))

    # 8. O(B*L*k) forward_patch_slots matches dense masked cross-attention in PyTorch and MLX.
    torch.manual_seed(0)
    t_cross = TernaryCrossAttention(16, 16, hidden_dim=16, num_heads=4, config=blt_cfg).eval()
    q = torch.randn(2, 8, 16)
    kv = torch.randn(2, 6, 16)  # P=3, k=2
    pids = torch.tensor([[0, 0, 1, 1, 2, 2, -1, -1], [0, 1, 1, 1, 2, 2, 2, -1]])
    valid = pids >= 0
    dense_mask = patch_membership_mask(pids.clamp_min(0), 3, patches_as_queries=False).repeat_interleave(2, dim=-1) & valid.unsqueeze(-1)
    expected = t_cross(q, kv, mask=dense_mask)
    actual = t_cross.forward_patch_slots(q, kv, pids, num_patches=3, k_slots=2, valid=valid)
    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)

    mx_cross = MLXTernaryCrossAttention(16, 16, hidden_dim=16, num_heads=4, config=blt_cfg)
    mx_q, mx_kv = mx.array(q.numpy()), mx.array(kv.numpy())
    mx_pids, mx_valid = mx.array(pids.numpy()), mx.array(valid.numpy())
    mx_dense = mx_cross(mx_q, mx_kv, mask=mx.array(dense_mask.numpy()))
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


def test_favor_feature_map_no_underflow_and_unit_proj_init() -> None:
    torch.manual_seed(0)
    cfg = TernaryConfig(
        vocab_size=32,
        hidden_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        head_dim=32,
        intermediate_size=256,
        block_size=2,
        path_window_size=4,
        infini_memory_expand=64,
        infini_feature_map="favor",
        use_engram=False,
        use_hadamard=False,
    )
    model = BitNetDeep(cfg)
    attn = model.layers[0].infini_attn
    # _init_weights must not shrink FAVOR+ memory_proj to std=0.02.
    assert float(attn.memory_proj.weight.detach().std()) > 0.5
    q = attn.q_norm(torch.randn(1, 4, 8, 32))
    k = attn.k_norm(torch.randn(1, 4, 8, 32))
    with torch.no_grad():
        sq = attn._sigma(q)
        sk = attn._sigma(k)
        den = (sq * sk.sum(dim=2, keepdim=True)).sum(dim=-1)
    # Denominator must stay well above _memory_eps (1e-6), not underflow by 32,000x.
    assert float(den.min()) > 1e-2


def test_packed_infini_memory_trains_without_cross_doc_leakage() -> None:
    torch.manual_seed(0)
    cfg = TernaryConfig(
        vocab_size=32,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        head_dim=16,
        intermediate_size=64,
        block_size=4,
        path_window_size=4,
        use_engram=False,
        use_hadamard=False,
    )
    model = BitNetDeep(cfg)
    # Two packed documents spanning 4 chunks of width 4: [doc0 x 8, doc1 x 8].
    seg = torch.tensor([[0] * 8 + [1] * 8])
    tokens_a = torch.randint(0, 32, (1, 16))
    tokens_b = tokens_a.clone()
    tokens_b[:, :8] = (tokens_b[:, :8] + 7) % 32

    model.eval()
    with torch.no_grad():
        out_a = model(tokens_a, segment_ids=seg)
        out_b = model(tokens_b, segment_ids=seg)
    # Zero cross-document leakage even with Infini memory active on both docs!
    assert torch.allclose(out_a[:, 8:], out_b[:, 8:], atol=1e-5, rtol=1e-5)

    # Infini gate must receive non-zero gradient on packed multi-chunk batches!
    model.train()
    model.zero_grad()
    loss = model(tokens_a, segment_ids=seg).sum()
    loss.backward()
    assert model.layers[0].infini_attn.gate.grad is not None
    assert float(model.layers[0].infini_attn.gate.grad.abs().max()) > 0.0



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
    cfg = TernaryConfig(
        vocab_size=32, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        head_dim=8, intermediate_size=32, use_engram=False, use_hadamard=False, attn_res_mode="kimi",
    )
    model = BitNetDeep(cfg)
    mud_params, fallback_params = split_parameters_for_cmud(model)
    mud_ids = {id(p) for p in mud_params}
    fb_ids = {id(p) for p in fallback_params}
    layer = model.layers[0]
    for param in (layer.infini_attn.path_conv_weight, layer.attn_res_mix.proj.weight, layer.mlp_res_mix.proj.weight):
        assert id(param) not in mud_ids
        assert id(param) in fb_ids

    assert not MLXCMUD._is_mud_parameter("blocks.0.attn.path_conv_weight", mx.zeros((16, 3)))
    assert not MLXCMUD._is_mud_parameter("blocks.0.attn_res_mix.proj.weight", mx.zeros((1, 16)))
    assert not MLXCMUD._is_mud_parameter("blocks.0.mlp_res_mix.proj.weight", mx.zeros((1, 16)))


def test_mlx_kimi_has_no_unused_sandwich_params_and_loads_legacy_ckpt(tmp_path) -> None:
    import json
    from mlx.utils import tree_flatten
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
    # Poison block 1's moe stats; querying layer_range=(0, 2) must ignore blocks[2:4].
    model.blocks[3].moe.last_usage = mx.full((2,), 100.0)
    d_slice, _, _, _ = model.rfmoe_aux_losses(1.0, 0.1, layer_range=(0, 2))
    d_all, _, _, _ = model.rfmoe_aux_losses(1.0, 0.1)
    mx.eval(d_slice, d_all)
    assert float(d_slice.item()) < 1.0
    assert float(d_all.item()) > 50.0


def test_torch_evaluate_caches_batches_and_resume_restores_mtp_and_density_lambda(monkeypatch) -> None:
    import argparse
    import training.runtime as runtime
    from training.checkpoint import TrainerState, restore_resume_args

    calls = {"builds": 0}

    def fake_build_batch_stream(*_args, **_kwargs):
        calls["builds"] += 1
        while True:
            yield {
                "input_ids": torch.randint(0, 32, (1, 4)),
                "labels": torch.randint(0, 32, (1, 4)),
                "segment_ids": torch.zeros((1, 4), dtype=torch.long),
                "label_segment_ids": torch.zeros((1, 4), dtype=torch.long),
            }

    monkeypatch.setattr(runtime, "build_batch_stream", fake_build_batch_stream)
    cfg = TernaryConfig(
        vocab_size=32, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        head_dim=8, intermediate_size=32, use_engram=False, use_hadamard=False,
    )
    model = BitNetDeep(cfg)
    args = argparse.Namespace(
        validation_batches=2, seed=0, shuffle_buffer_size=4, validation_offset_examples=0,
        sequence_length=4, max_document_tokens=8, micro_batch_size=1,
    )
    cache: list = []
    m1 = runtime.evaluate(model, None, [], args, torch.device("cpu"), False, None, cached_batches=cache)
    m2 = runtime.evaluate(model, None, [], args, torch.device("cpu"), False, None, cached_batches=cache)
    assert calls["builds"] == 1 and len(cache) == 2 and m1 == m2

    # restore_resume_args must restore mtp_depth and TrainerState must persist density_lambda.
    ns = argparse.Namespace(mtp_depth=0)
    saved = {
        "total_tokens": 100, "micro_batch_size": 1, "sequence_length": 4,
        "grad_accumulation_steps": 1, "warmup_steps": 1, "warmup_ratio": 0.0,
        "cooldown_steps": 0, "cooldown_ratio": 0.0, "min_lr_ratio": 0.1,
        "learning_rate": 3e-4, "mud_learning_rate": 1e-3, "mtp_depth": 3,
    }
    restore_resume_args(ns, saved)
    assert ns.mtp_depth == 3
    assert TrainerState(step=5, density_lambda=0.025).density_lambda == 0.025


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


def test_kimi_engram_enters_residual_stream_in_torch_and_mlx() -> None:
    torch.manual_seed(0)
    cfg = TernaryConfig(
        vocab_size=32, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        head_dim=8, intermediate_size=32, block_size=1, path_window_size=4,
        use_engram=True, engram_layer_ids=(0,), engram_vocab_size=17,
        engram_num_heads=2, engram_head_dim=4, use_hadamard=False, attn_res_mode="kimi",
    )
    from layers.hybrid_block import HybridTransformerBlock

    block = HybridTransformerBlock(cfg, layer_id=0)
    with torch.no_grad():
        block.infini_attn.o_proj.weight.zero_()
        block.ffn_down.weight.zero_()
        block.engram.value_proj.weight.fill_(0.5)
    x = torch.randn(1, 4, 16)
    ids = torch.tensor([[1, 2, 3, 4]])
    stream = AttnResStream.start(x, group_size=2, attn_mix=block.attn_res_mix, mlp_mix=block.mlp_res_mix)
    out = block(stream, input_ids=ids).hidden()
    # Even with attention & MLP outputs zeroed, Engram delta must reach stream.hidden().
    assert not torch.allclose(out, x, atol=1e-4)


def test_infini_load_memory_clones_initialized_and_autocast_fp32() -> None:
    cfg = TernaryConfig(
        hidden_size=32, num_attention_heads=2, head_dim=16, block_size=2,
        path_window_size=4, use_hadamard=False,
    )
    attn = InfiniAttention(cfg)
    _ = attn(torch.randn(1, 8, 32))
    snap = attn.get_memory_state()
    attn.load_memory_state(snap)
    attn.reset_memory()
    assert bool(snap["memory_initialized"].all())

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = attn(torch.randn(1, 8, 32, dtype=torch.bfloat16))
    assert torch.isfinite(out).all()


def test_blt_facebook_teacher_captures_post_norm_decoder_hidden() -> None:
    import torch.nn as nn
    from blt.teacher.facebook_blt import FacebookBLTTeacher

    class _ScaleNorm(nn.Module):
        def forward(self, x):
            return x * 3.0

    class _Enc(nn.Module):
        def forward(self, *, tokens, **kwargs):
            h = tokens.float().unsqueeze(-1).repeat(1, 1, 4)
            return (h, None), None

    class _Glob(nn.Module):
        def forward(self, *, embeds, tokens):
            return embeds, None

    class _Dec(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = _ScaleNorm()

        def forward(self, *, tokens, embeds, patch_embeds, cross_mask):
            return self.norm(embeds), None

    class _Fake(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_size = 4
            self.patching_mode = "entropy"
            self.boe_id = 0
            self.eos_id = 2
            self.local_encoder = _Enc()
            self.global_transformer = _Glob()
            self.local_decoder = _Dec()

        def forward(self, *, tokens, patch_lengths):
            (h, _), _ = self.local_encoder(tokens=tokens)
            p = h[:, : patch_lengths.size(1)]
            g, _ = self.global_transformer(embeds=p, tokens=tokens)
            out, _ = self.local_decoder(tokens=tokens, embeds=h, patch_embeds=g, cross_mask=None)
            return out

    from blt.patching.teacher_patcher import patch_ids_from_lengths

    teacher = FacebookBLTTeacher(
        model=_Fake(),
        upstream={"patch_ids_from_lengths": patch_ids_from_lengths},
    )
    tokens = torch.tensor([[1, 2, 3, 4]])
    out = teacher._forward_trimmed(tokens, torch.tensor([[1, 3]]))
    # Post-norm output is 3x embeds, NOT 1x pre-norm embeds.
    assert torch.allclose(out.decoder_hidden, tokens.float().unsqueeze(-1).repeat(1, 1, 4) * 3.0)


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


def test_blt_generate_student_entropy_rollback_clean_and_lazy_extend() -> None:
    from blt.generate import GenerationStats, _Patching, _verify, generate as torch_blt_generate
    from blt.mlx_generate import generate as mlx_blt_generate

    torch.manual_seed(0)
    cfg = TernaryBLTConfig(
        local_dim=16, global_dim=16, decoder_dim=16,
        n_layers_local_encoder=1, n_layers_global=1, n_layers_local_decoder=1,
        n_heads_local_encoder=2, n_heads_global=2, n_heads_local_decoder=2, n_heads_cross=2,
        patch_size=3, use_hadamard=False,
    )
    model = TernaryBLTModel(cfg).eval()

    from blt.patching.student_entropy import StudentEntropyModel

    # Deterministic content-dependent patcher (like StudentEntropyModel):
    # opens a new patch whenever byte == target_byte, else stays in current patch.
    class _TriggerPatcher(StudentEntropyModel):
        def __init__(self, trigger_byte: int) -> None:
            torch.nn.Module.__init__(self)
            self.trigger_byte = trigger_byte

        def predict_patch_lengths(
            self, tokens: torch.Tensor, threshold: float = 0.0, **kwargs
        ) -> torch.Tensor:
            starts = tokens == self.trigger_byte
            starts[:, 0] = True
            from blt.patching.entropy_model import patch_lengths_from_starts
            return patch_lengths_from_starts(starts)

    # Craft a candidate where position 2 (rejected draft) is NOT target_byte (stays in patch 0),
    # while model's verified replacement for position 2 IS target_byte (opens patch 1).
    committed = torch.tensor([[1, 10]], dtype=torch.long)
    candidate = torch.tensor([[1, 10, 11, 12]], dtype=torch.long)
    with torch.no_grad():
        base_out = model(candidate, patch_lengths=_TriggerPatcher(42).predict_patch_lengths(candidate))
        target_byte = int(base_out.logits[0, 1].argmax().item())

    # Ensure candidate[0, 2] != target_byte so rejection occurs at cut=2 and replacement opens patch 1.
    if candidate[0, 2].item() == target_byte:
        candidate[0, 2] = (target_byte + 1) % cfg.vocab_size
    patching = _Patching(_TriggerPatcher(target_byte))
    stats = GenerationStats()
    with torch.no_grad():
        tokens, latents, _, next_id = _verify(model, committed, candidate, patching, stats)
        clean_out = model(tokens[:, :2], patch_lengths=patching.patch_lengths(tokens[:, :2]))
    assert next_id == 1
    assert torch.allclose(latents, clean_out.global_hidden[:, :1], atol=1e-5)

    # Lazy extend in both PyTorch and MLX BLT-S matches AR (speculation_window=0) identically.
    prompt = torch.tensor([[cfg.bos_id, 65, 66, 67]], dtype=torch.long)
    ar_toks, _ = torch_blt_generate(model, prompt, max_new_bytes=6, speculation_window=0)
    spec_toks, spec_stats = torch_blt_generate(model, prompt, max_new_bytes=6, speculation_window=3)
    assert torch.equal(ar_toks, spec_toks)
    assert spec_stats.draft_encoder > 0

    mx_model = MLXTernaryBLTModel(cfg)
    mx_prompt = mx.array([[cfg.bos_id, 65, 66, 67]], dtype=mx.int32)
    mx_ar, _ = mlx_blt_generate(mx_model, mx_prompt, max_new_bytes=6, speculation_window=0)
    mx_spec, _ = mlx_blt_generate(mx_model, mx_prompt, max_new_bytes=6, speculation_window=3)
    assert mx.array_equal(mx_ar, mx_spec).item()


def test_arch_upgrade_init_missing_ffn_mid_identity_hadamard_passthrough() -> None:
    from training.arch_upgrade import init_missing_ffn_mid_identity

    cfg = TernaryConfig(
        vocab_size=32, hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
        head_dim=16, intermediate_size=64, use_engram=False, use_hadamard=True,
    )
    model = BitNetDeep(cfg)
    with torch.no_grad():
        model.layers[0].ffn_mid.weight.normal_()
    upgraded = init_missing_ffn_mid_identity(model, ["layers.0.ffn_mid.weight"])
    assert upgraded == ["layers.0.ffn_mid.weight"]
    x = torch.randn(2, 4, 64)
    with torch.no_grad():
        out = model.layers[0].ffn_mid(x)
    assert torch.allclose(out, x, atol=1e-4, rtol=1e-4)


def test_hierarchical_tokenizer_unbounded_encode_over_8192() -> None:
    tok = HierarchicalTokenizer(max_patch_size=8, vocab_size_target=512)
    long_text = "abc def ghi jkl " * 1500
    full_ids = tok.encode(long_text, max_length=None)
    assert len(full_ids) > 8192
