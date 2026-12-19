"""Head-to-head MLX throughput benchmark: Ternary H-Net vs Ternary BLT.

Compares matched-backbone (8-layer global/main width-512, byte width-256)
models in ``bfloat16`` with compiled ``CMUD`` updates on raw bytes:
  1. Training throughput (bytes/sec, ms/step, peak GiB) across L in {256, 512, 1024, 2048}.
  2. Autoregressive generation throughput (bytes/sec, global/main passes) over 64 bytes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np

from blt.config import TernaryBLTConfig
from blt.mlx_data import ByteCorpus
from blt.mlx_generate import generate as blt_generate
from blt.mlx_model import MLXTernaryBLTModel
from blt.mlx_train import MLXBLTTrainer, TrainingConfig
from hnet.config import TernaryHNetConfig
from hnet.mlx_generate import generate as hnet_generate
from hnet.mlx_model import MLXTernaryHNetModel
from hnet.mlx_train import HNetTrainingConfig, MLXHNetTrainer


def _param_count(model) -> int:
    return int(sum(v.size for _, v in tree_flatten(model.trainable_parameters())))


def _blt_config() -> TernaryBLTConfig:
    return TernaryBLTConfig(
        local_dim=256,
        global_dim=512,
        decoder_dim=256,
        n_layers_local_encoder=1,
        n_layers_global=8,
        n_layers_local_decoder=7,
        n_heads_local_encoder=4,
        n_heads_global=8,
        n_heads_local_decoder=4,
        n_heads_cross=4,
        local_window=128,
        patch_size=4,
        use_hadamard=True,
    )


def _hnet_1stage_mamba_config() -> TernaryHNetConfig:
    return TernaryHNetConfig(
        stage_dims=(256, 512),
        encoder_layers=(4,),
        decoder_layers=(4,),
        target_ratios=(4.5,),
        mixer="mamba2",
        mamba_d_state=32,
        mamba_d_conv=4,
        mamba_expand=2,
        mamba_head_dim=64,
        mamba_chunk_size=64,
        n_layers_main=8,
        n_heads_main=8,
        ffn_multiplier_main=4.0,
        capacity_factor=1.35,
        use_hadamard=True,
    )


def _hnet_1stage_xfmr_config() -> TernaryHNetConfig:
    return TernaryHNetConfig(
        stage_dims=(256, 512),
        encoder_layers=(2,),
        decoder_layers=(2,),
        target_ratios=(4.5,),
        mixer="transformer",
        stage_heads=(4,),
        local_window=128,
        n_layers_main=8,
        n_heads_main=8,
        ffn_multiplier_main=4.0,
        ffn_multiplier_stage=4.0,
        capacity_factor=1.35,
        use_hadamard=True,
    )


def _hnet_2stage_mamba_config() -> TernaryHNetConfig:
    return TernaryHNetConfig(
        stage_dims=(256, 384, 512),
        encoder_layers=(2, 2),
        decoder_layers=(2, 2),
        target_ratios=(2.5, 2.5),
        mixer="mamba2",
        mamba_d_state=32,
        mamba_d_conv=4,
        mamba_expand=2,
        mamba_head_dim=64,
        mamba_chunk_size=64,
        n_layers_main=8,
        n_heads_main=8,
        ffn_multiplier_main=4.0,
        capacity_factor=1.35,
        use_hadamard=True,
    )


def bench_train_blt(corpus_path: Path, seq_len: int, batch_size: int, warmup: int, steps: int) -> dict:
    mx.random.seed(1337)
    cfg = _blt_config()
    model = MLXTernaryBLTModel(cfg)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    params = _param_count(model)

    corpus = ByteCorpus(corpus_path, seq_len=seq_len, offset=cfg.offset)
    trainer = MLXBLTTrainer(
        model,
        corpus,
        TrainingConfig(
            steps=warmup + steps + 2,
            batch_size=batch_size,
            compile_step=True,
            logits_kl=0.0,
            patches_per_sequence=seq_len // 4,
            warmup_steps=0,
            mud_master_dtype="float16",
        ),
    )
    mx.eval(trainer.optimizer.state)

    for s in range(warmup):
        trainer.step(trainer.sample_batch(), s)

    times = []
    mx.reset_peak_memory()
    for s in range(steps):
        batch = trainer.sample_batch()
        t0 = time.perf_counter()
        trainer.step(batch, warmup + s)
        times.append(time.perf_counter() - t0)
    peak_gib = mx.get_peak_memory() / (1024 ** 3)
    med_s = median(times)
    del trainer, model
    mx.clear_cache()
    return {
        "model": "BLT (compiled_apply)",
        "seq_len": seq_len,
        "batch_size": batch_size,
        "params": params,
        "median_ms": med_s * 1000.0,
        "bytes_per_s": (batch_size * seq_len) / med_s,
        "peak_gib": peak_gib,
    }


def bench_train_hnet(
    name: str,
    cfg: TernaryHNetConfig,
    corpus_path: Path,
    seq_len: int,
    batch_size: int,
    warmup: int,
    steps: int,
) -> dict:
    mx.random.seed(1337)
    model = MLXTernaryHNetModel(cfg)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    params = _param_count(model)

    corpus = ByteCorpus(corpus_path, seq_len=seq_len, offset=cfg.offset)
    trainer = MLXHNetTrainer(
        model,
        corpus,
        HNetTrainingConfig(
            steps=warmup + steps + 2,
            batch_size=batch_size,
            compile_step=True,
            warmup_steps=0,
            mud_master_dtype="float16",
        ),
    )
    mx.eval(trainer.optimizer.state)

    for s in range(warmup):
        trainer.step(s)

    times = []
    comp_ratios = []
    mx.reset_peak_memory()
    for s in range(steps):
        t0 = time.perf_counter()
        m = trainer.step(warmup + s)
        times.append(time.perf_counter() - t0)
        comp_ratios.append(m["compression_ratio"])
    peak_gib = mx.get_peak_memory() / (1024 ** 3)
    med_s = median(times)
    del trainer, model
    mx.clear_cache()
    return {
        "model": name,
        "seq_len": seq_len,
        "batch_size": batch_size,
        "params": params,
        "median_ms": med_s * 1000.0,
        "bytes_per_s": (batch_size * seq_len) / med_s,
        "peak_gib": peak_gib,
        "median_compression": median(comp_ratios),
    }


def bench_generation(n_new: int = 64) -> list[dict]:
    prompt_bytes = [1, *[65 + (i % 26) for i in range(31)]]
    prompt = mx.array([prompt_bytes], dtype=mx.int32)
    mx.eval(prompt)
    results = []

    # BLT AR and BLT-S
    mx.random.seed(7)
    blt_model = MLXTernaryBLTModel(_blt_config())
    blt_model.set_dtype(mx.bfloat16)
    mx.eval(blt_model.parameters())
    blt_params = _param_count(blt_model)
    for label, spec in [("BLT AR (k=0)", 0), ("BLT-S (k=4)", 4)]:
        _ = blt_generate(blt_model, prompt, max_new_bytes=8, speculation_window=spec, eos_id=-1)
        t0 = time.perf_counter()
        toks, st = blt_generate(blt_model, prompt, max_new_bytes=n_new, speculation_window=spec, eos_id=-1)
        mx.eval(toks)
        dt = time.perf_counter() - t0
        results.append({
            "model": label,
            "params": blt_params,
            "bytes": n_new,
            "ms": dt * 1000.0,
            "bytes_per_s": n_new / dt,
            "global_passes": st.global_model,
        })
    del blt_model
    mx.clear_cache()

    # H-Net variants
    for label, cfg in [
        ("H-Net 1S (Mamba-2)", _hnet_1stage_mamba_config()),
        ("H-Net 1S (Transformer)", _hnet_1stage_xfmr_config()),
        ("H-Net 2S (Mamba-2)", _hnet_2stage_mamba_config()),
    ]:
        mx.random.seed(7)
        hmodel = MLXTernaryHNetModel(cfg)
        hmodel.set_dtype(mx.bfloat16)
        mx.eval(hmodel.parameters())
        hparams = _param_count(hmodel)
        _ = hnet_generate(hmodel, prompt, max_new_bytes=8, eos_id=-1)
        t0 = time.perf_counter()
        toks, st = hnet_generate(hmodel, prompt, max_new_bytes=n_new, eos_id=-1)
        mx.eval(toks)
        dt = time.perf_counter() - t0
        results.append({
            "model": label,
            "params": hparams,
            "bytes": n_new,
            "ms": dt * 1000.0,
            "bytes_per_s": n_new / dt,
            "global_passes": st.main_steps,
            "bytes_per_main_step": st.bytes_per_main_step,
        })
        del hmodel
        mx.clear_cache()

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq-lengths", type=int, nargs="+", default=[256, 512, 1024, 2048])
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--gen-bytes", type=int, default=64)
    parser.add_argument("--single-arm", type=str, default=None)
    parser.add_argument("--corpus-file", type=str, default=None)
    args = parser.parse_args()

    if args.single_arm is not None:
        corpus_path = Path(args.corpus_file)
        L = args.seq_lengths[0]
        if args.single_arm == "blt":
            row = bench_train_blt(corpus_path, L, args.batch_size, args.warmup, args.steps)
        elif args.single_arm == "hnet_1s_mamba":
            row = bench_train_hnet("H-Net 1S (Mamba-2)", _hnet_1stage_mamba_config(), corpus_path, L, args.batch_size, args.warmup, args.steps)
        elif args.single_arm == "hnet_1s_xfmr":
            row = bench_train_hnet("H-Net 1S (Transformer)", _hnet_1stage_xfmr_config(), corpus_path, L, args.batch_size, args.warmup, args.steps)
        elif args.single_arm == "hnet_2s_mamba":
            row = bench_train_hnet("H-Net 2S (Mamba-2)", _hnet_2stage_mamba_config(), corpus_path, L, args.batch_size, args.warmup, args.steps)
        else:
            raise ValueError(f"unknown arm: {args.single_arm}")
        print(json.dumps(row), flush=True)
        return

    with tempfile.TemporaryDirectory(prefix="hnet-vs-blt-") as tmpdir:
        corpus_path = Path(tmpdir) / "corpus.bin"
        sample_text = (
            "Dynamic chunking learns content-dependent boundaries end-to-end without fixed tokenizers. "
            "Hierarchical networks compress predictable spans into compact latent chunks and expand them "
            "smoothly back to byte resolution using exponential moving averages.\n"
        ).encode("utf-8")
        corpus_path.write_bytes(sample_text * 400)

        print("=== TRAINING THROUGHPUT (MLX bfloat16, compiled CMUD, fp16 master, isolated processes) ===", flush=True)
        arms = ["blt", "hnet_1s_mamba", "hnet_1s_xfmr", "hnet_2s_mamba"]
        for L in args.seq_lengths:
            rows = []
            for arm in arms:
                proc = subprocess.run(
                    [
                        sys.executable,
                        __file__,
                        "--single-arm", arm,
                        "--corpus-file", str(corpus_path),
                        "--seq-lengths", str(L),
                        "--batch-size", str(args.batch_size),
                        "--warmup", str(args.warmup),
                        "--steps", str(args.steps),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                rows.append(json.loads(proc.stdout.strip().splitlines()[-1]))
            blt_bps = rows[0]["bytes_per_s"]
            blt_mem = rows[0]["peak_gib"]
            for row in rows:
                row["vs_blt_x"] = row["bytes_per_s"] / blt_bps
                row["mem_vs_blt_x"] = blt_mem / max(row["peak_gib"], 1e-6)
                print(json.dumps(row), flush=True)

    if args.gen_bytes > 0:
        print("=== GENERATION THROUGHPUT (MLX bfloat16, pinned weights) ===", flush=True)
        gen_rows = bench_generation(n_new=args.gen_bytes)
        blt_ar_bps = gen_rows[0]["bytes_per_s"]
        for row in gen_rows:
            row["vs_blt_ar_x"] = row["bytes_per_s"] / blt_ar_bps
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
