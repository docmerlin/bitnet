"""MLX training for the ternary BLT student, from a raw corpus or a cached teacher.

The teacher never runs here. :mod:`blt.teacher_cache` holds its top-k logits and
patch boundaries, dumped once under torch, so this loop touches numpy and MLX
only -- which is the whole reason the cache exists.

Two consequences of training from a cache, both deliberate:

- Patch boundaries are the teacher's, replayed from disk. There is no
  student-patcher mode here; the torch trainer's ``teacher_then_student``
  schedule needs a live teacher to compare against.
- Only ``hard_ce`` and ``logits_kl`` are available. See :mod:`blt.mlx_losses` for
  why the hidden-state MSE terms are absent rather than silently zero.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from blt.config import TernaryBLTConfig
from blt.mlx_data import ByteCorpus
from blt.mlx_entropy_model import MLXByteEntropyModel, load_entropy_model
from blt.mlx_losses import MLXDistillationLossWeights, blt_distillation_loss, masked_mean
from blt.mlx_model import MLXTernaryBLTModel
from blt.mlx_patching import build_uniform_patch_lengths, pad_patch_lengths_to_bucket
from blt.teacher_cache import TeacherCache
from mlx_optim import CMUD


# MUD whitens each 2D parameter in row blocks. Left unset, ``mud_decorrelate``
# takes the whole matrix as one block and does a [rows, rows] triangular solve
# per parameter, which at BLT's widths costs 8.4s per step against a 195ms
# forward+backward -- 96% of training spent in the optimizer. Blocking at 64
# rows measures 26x faster end to end and is what the BitNet trainer already
# defaults to (``mlx_train.py --mud-block-size``). 32 is marginally faster still
# but was never validated for quality, and this repo's own sweep found 64
# reached better perplexity than 256.
MUD_BLOCK_SIZE = 64


class BLTCMUD(CMUD):
    """CMUD with BLT's embedding routed to the fallback optimizer.

    ``CMUD._is_mud_parameter`` excludes parameters whose path ends in
    ``embedding.weight``. BLT's is ``byte_embeddings.weight`` -- plural -- so it
    would otherwise be handed to MUD, which whitens 2D parameters and is the
    wrong treatment for a lookup table.
    """

    def __init__(self, *, block_size: int | None = MUD_BLOCK_SIZE, **kwargs) -> None:
        super().__init__(block_size=block_size, **kwargs)

    @staticmethod
    def _is_embedding_parameter(path: str, parameter: mx.array) -> bool:
        if path.endswith("byte_embeddings.weight") or path.endswith("output_head.weight"):
            return True
        return CMUD._is_embedding_parameter(path, parameter)

    @classmethod
    def _is_mud_parameter(cls, path: str, parameter: mx.array) -> bool:
        if cls._is_embedding_parameter(path, parameter):
            return False
        return CMUD._is_mud_parameter(path, parameter)


@dataclass
class TrainingConfig:
    steps: int = 1000
    batch_size: int = 8
    learning_rate: float = 2e-3
    fallback_learning_rate: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 50
    temperature: float = 1.0
    hard_ce: float = 1.0
    logits_kl: float = 1.0
    grad_clip: float = 1.0
    log_every: int = 10
    seed: int = 0
    mud_block_size: int = MUD_BLOCK_SIZE
    mud_eight_bit: bool = False
    mud_master_dtype: str = "float16"
    compile_step: bool = True
    # Patch-count bucket for compiled runs; see pad_patch_lengths_to_bucket.
    # Ignored when patches_per_sequence is set, and unsafe with the BitNet
    # global backbone -- see blt.mlx_global.
    patch_bucket: int = 32
    # Fixed positional uniform patches, not entropy-ranked. Gives causal, stable
    # shapes without padding, which the BitNet backbone needs to run compiled.
    patches_per_sequence: int | None = None
    grad_accumulation_steps: int = 1
    mtp_loss_coef: float = 0.3


def learning_rate_at(step: int, config: TrainingConfig) -> float:
    """Linear warmup into a cosine decay."""
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / max(config.warmup_steps, 1)
    span = max(config.steps - config.warmup_steps, 1)
    progress = min((step - config.warmup_steps) / span, 1.0)
    return config.learning_rate * 0.5 * (1.0 + math.cos(math.pi * progress))


def _source_is_unpadded(source) -> bool:
    """Host-side: ByteCorpus never pads; a teacher cache may.

    Used once at trainer init so compiled steps do not inspect masks on device.
    """
    if isinstance(source, ByteCorpus):
        return True
    arrays = getattr(source, "_arrays", None)
    if not arrays or "mask" not in arrays:
        return False
    return bool(np.all(np.asarray(arrays["mask"])))


def clip_gradients(gradients, max_norm: float):
    """Global-norm clip. Returns ``(gradients, norm)``; norm is pre-clip."""
    flat = [g for _, g in tree_flatten(gradients)]
    total = mx.sqrt(sum(mx.sum(g.astype(mx.float32) ** 2) for g in flat))
    if max_norm <= 0.0:
        return gradients, total
    scale = mx.minimum(max_norm / mx.maximum(total, 1e-6), 1.0)
    return tree_unflatten([(name, g * scale) for name, g in tree_flatten(gradients)]), total


def shifted_labels(tokens: mx.array, mask: mx.array, pad_id: int) -> tuple[mx.array, mx.array]:
    """Next-byte targets, with the final position dropped from the loss.

    Position ``t`` predicts byte ``t+1``; the last position has no target, so its
    mask entry is cleared rather than left pointing at wrapped-around garbage.
    """
    labels = mx.concatenate([tokens[:, 1:], mx.full((tokens.shape[0], 1), pad_id, tokens.dtype)], axis=1)
    loss_mask = mx.concatenate([mask[:, 1:], mx.zeros((mask.shape[0], 1), dtype=mx.bool_)], axis=1)
    return labels.astype(mx.int32), loss_mask & mask


def mtp_head_index(step_index: int, microbatch_index: int, accumulation_steps: int, depth: int) -> int:
    return (step_index * accumulation_steps + microbatch_index) % depth


def shifted_mtp_labels(
    labels: mx.array,
    loss_mask: mx.array,
    index: int,
) -> tuple[mx.array, mx.array]:
    shift = index + 1
    shifted = mx.concatenate(
        [labels[:, shift:], mx.zeros_like(labels[:, :shift])],
        axis=1,
    )
    valid = mx.concatenate(
        [loss_mask[:, shift:], mx.zeros(loss_mask[:, :shift].shape, dtype=mx.bool_)],
        axis=1,
    )
    return mx.where(valid, shifted, 0).astype(mx.int32), valid


class MLXBLTTrainer:
    def __init__(
        self,
        model: MLXTernaryBLTModel,
        source: TeacherCache | ByteCorpus,
        config: TrainingConfig,
        *,
        optimizer=None,
        patcher: MLXByteEntropyModel | None = None,
    ) -> None:
        self.model = model
        self.source = source
        self.config = config
        if config.grad_accumulation_steps < 1:
            raise ValueError("grad_accumulation_steps must be positive")
        if config.mtp_loss_coef < 0:
            raise ValueError("mtp_loss_coef must be non-negative")
        self.patcher = patcher
        self.weights = MLXDistillationLossWeights(
            hard_ce=config.hard_ce, logits_kl=config.logits_kl
        )
        # A raw corpus carries no teacher, so the KL term has nothing to match.
        # Better to say so than to train silently on hard CE alone while the
        # caller believes distillation is running.
        self.has_teacher = isinstance(source, TeacherCache)
        if self.weights.logits_kl > 0.0 and not self.has_teacher:
            raise ValueError(
                "logits_kl > 0 needs a TeacherCache; a ByteCorpus has no teacher "
                "distribution. Pass --logits-kl 0 to train from scratch."
            )
        if self.weights.hard_ce <= 0.0 and not self.has_teacher:
            raise ValueError("training from a raw corpus needs hard_ce > 0")

        self.optimizer = optimizer or BLTCMUD(
            mud_learning_rate=config.learning_rate,
            fallback_learning_rate=config.fallback_learning_rate,
            weight_decay=config.weight_decay,
            block_size=config.mud_block_size,
            mud_eight_bit=config.mud_eight_bit,
            mud_master_dtype=config.mud_master_dtype,
        )
        # CMUD masters contain parameter values, so lazy initialization from
        # gradients would corrupt the very first eager update as well.
        self.optimizer.init(self.model.trainable_parameters())
        self._rng = np.random.default_rng(config.seed)
        self._unpadded = _source_is_unpadded(source)
        self._loss_and_grad = nn.value_and_grad(self.model, self._loss)
        self._apply_step = None
        # Config-time rather than per-batch: detecting padding means reading the
        # mask, which forces a sync and blocks compilation.
        if not getattr(model.global_transformer, "accepts_padding", True) and config.patches_per_sequence is None:
            entropy_pads = patcher is not None and (config.patch_bucket > 0 or config.batch_size > 1)
            cache_pads = False
            if self.has_teacher:
                arrays = getattr(source, "_arrays", None)
                if arrays and "patch_lengths" in arrays:
                    cache_pads = bool(np.any(np.asarray(arrays["patch_lengths"]) == 0))
            if entropy_pads or cache_pads:
                raise ValueError(
                    "this global backbone cannot take padded patches, but the configured "
                    "patching/source produces zero-padded patches. Set patches_per_sequence "
                    "for fixed-width unpadded patches (or use batch_size=1, patch_bucket=0 "
                    "with an entropy patcher)."
                )
        if config.compile_step:
            # The forward validates its attention mask by reading it, which
            # forces a sync and makes compilation impossible. Batches here are
            # built from numpy masks that are suffix-padded by construction, so
            # the check has nothing to catch and is turned off rather than
            # working around.
            self.model.validate_inputs = False
            if hasattr(self.model.global_transformer, "validate_inputs"):
                self.model.global_transformer.validate_inputs = False
            self._loss_and_grad = mx.compile(
                self._loss_and_grad, inputs=[self.model.state], outputs=[self.model.state]
            )
            # Clip + optimizer are a separate compiled closure, matching root
            # mlx_train.create_apply_step. Init state before tracing so the
            # first apply does not rebuild the graph. Do not fuse this with
            # the gradient transform.
            apply_state = [self.model.state, self.optimizer.state]
            grad_clip = config.grad_clip
            learning_rate = config.learning_rate

            def apply_step(gradients, lr_scale):
                if hasattr(self.optimizer, "set_lr_multiplier"):
                    self.optimizer.set_lr_multiplier(lr_scale)
                else:
                    self.optimizer.learning_rate = lr_scale * learning_rate
                gradients, grad_norm = clip_gradients(gradients, grad_clip)
                self.optimizer.update(self.model, gradients)
                return grad_norm

            self._apply_step = mx.compile(
                apply_step, inputs=apply_state, outputs=apply_state
            )

    def _terms(self, batch: dict[str, mx.array]):
        output = self.model(
            batch["tokens"],
            attention_mask=batch["mask"],
            patch_lengths=None if "uniform_patches" in batch else batch["patch_lengths"],
            unpadded=self._unpadded,
        )
        loss, metrics = blt_distillation_loss(
            output.logits,
            labels=batch["labels"],
            attention_mask=batch["loss_mask"],
            weights=self.weights,
            temperature=self.config.temperature,
            teacher_topk_indices=batch.get("topk_indices"),
            teacher_topk_logits=batch.get("topk_logits"),
        )
        if self.model.config.mtp_depth > 0 and self.config.mtp_loss_coef > 0:
            mtp_logits = self.model.selected_mtp_logits(output.decoder_hidden, batch["mtp_index"])
            mtp_token_ce = nn.losses.cross_entropy(
                mtp_logits.astype(mx.float32),
                batch["mtp_labels"],
                reduction="none",
            )
            mtp_ce = masked_mean(mtp_token_ce, batch["mtp_loss_mask"])
            loss = loss + self.config.mtp_loss_coef * mtp_ce
            metrics["mtp_ce"] = mtp_ce
            metrics["loss"] = loss
        return loss, metrics

    def _loss(self, batch: dict[str, mx.array]):
        """Return scalar loss with metric arrays as gradient auxiliaries."""
        return self._terms(batch)

    def loss_breakdown(self, batch: dict[str, mx.array]) -> dict[str, float]:
        """Per-term metrics for one batch. Uncompiled, so only call it to log."""
        _, metrics = self._terms(batch)
        mx.eval(list(metrics.values()))
        return {name: float(value) for name, value in metrics.items()}

    def patch_lengths_for(self, tokens: mx.array) -> mx.array:
        """Boundaries for a raw batch: the entropy patcher, or uniform widths.

        Kept out of the gradient either way -- patching is a decision about the
        input, not something the student's loss should be able to move.
        """
        if self.patcher is None:
            return build_uniform_patch_lengths(
                tokens.shape[0], tokens.shape[1], self.model.config.patch_size
            )
        # A fixed count already yields one shape, so no padding is needed --
        # the only option the BitNet global backbone can use, since padding
        # perturbs it (see blt.mlx_global).
        if self.config.patches_per_sequence is not None:
            return mx.stop_gradient(
                self.patcher.predict_patch_lengths(
                    tokens, num_patches=self.config.patches_per_sequence
                )
            )
        lengths = mx.stop_gradient(self.patcher.predict_patch_lengths(tokens))
        # Otherwise entropy patching changes the patch count almost every batch,
        # which would make a compiled step recompile continuously. patch_bucket=0
        # opts out.
        if self.config.patch_bucket <= 0:
            return lengths
        return pad_patch_lengths_to_bucket(lengths, self.config.patch_bucket)

    def sample_batch(self, mtp_index: int = 0) -> dict[str, mx.array]:
        indices = self._rng.integers(0, len(self.source), size=self.config.batch_size)
        raw = self.source.batch(indices)
        tokens = mx.array(raw["tokens"])
        mask = mx.array(raw["mask"])
        if self.model.config.mtp_depth > 0:
            if self.model.config.mtp_depth >= tokens.shape[1] - 1:
                raise ValueError("mtp_depth must leave at least one valid future-byte target")
            if not 0 <= mtp_index < self.model.config.mtp_depth:
                raise ValueError("mtp_index must be within configured MTP depth")
        labels, loss_mask = shifted_labels(tokens, mask, self.model.config.pad_id)
        batch = {
            "tokens": tokens,
            "mask": mask,
            "patch_lengths": (
                mx.array(raw["patch_lengths"])
                if "patch_lengths" in raw
                else self.patch_lengths_for(tokens)
            ),
            "labels": labels,
            "loss_mask": loss_mask,
        }
        if self.has_teacher:
            batch["topk_indices"] = mx.array(raw["topk_indices"])
            batch["topk_logits"] = mx.array(raw["topk_logits"])
        if "patch_lengths" not in raw and self.patcher is None:
            batch["uniform_patches"] = mx.array(True)
        if self.model.config.mtp_depth > 0 and self.config.mtp_loss_coef > 0:
            mtp_labels, mtp_loss_mask = shifted_mtp_labels(labels, loss_mask, mtp_index)
            batch["mtp_labels"] = mtp_labels
            batch["mtp_loss_mask"] = mtp_loss_mask
            batch["mtp_index"] = mx.array(mtp_index, dtype=mx.int32)
        return batch

    def step(
        self, batch: dict[str, mx.array], step_index: int, *, breakdown: bool = False
    ) -> dict[str, float]:
        rate = learning_rate_at(step_index, self.config)
        multiplier = rate / self.config.learning_rate if self.config.learning_rate else 0.0

        (loss, loss_metrics), gradients = self._loss_and_grad(batch)
        # Materialize the gradient graph before the optimizer closure, the same
        # boundary root mlx_train keeps between create_gradient_step and apply.
        mx.eval(loss, gradients, *(loss_metrics.values() if breakdown else ()))
        if self._apply_step is not None:
            grad_norm = self._apply_step(gradients, mx.array(multiplier, dtype=mx.float32))
        else:
            if hasattr(self.optimizer, "set_lr_multiplier"):
                self.optimizer.set_lr_multiplier(multiplier)
            else:
                self.optimizer.learning_rate = rate
            gradients, grad_norm = clip_gradients(gradients, self.config.grad_clip)
            self.optimizer.update(self.model, gradients)
        mx.eval(self.model.parameters(), self.optimizer.state, grad_norm)

        metrics = {"loss": float(loss), "grad_norm": float(grad_norm), "learning_rate": rate}
        if breakdown:
            metrics.update({name: float(value) for name, value in loss_metrics.items()})
        return metrics

    def accumulated_step(
        self,
        batches: list[dict[str, mx.array]],
        step_index: int,
        *,
        breakdown: bool = False,
    ) -> dict[str, float]:
        if not batches:
            raise ValueError("accumulated_step needs at least one batch")
        rate = learning_rate_at(step_index, self.config)
        multiplier = rate / self.config.learning_rate if self.config.learning_rate else 0.0

        accumulated = None
        metric_sums: dict[str, float] = {}
        for batch in batches:
            (loss, loss_metrics), gradients = self._loss_and_grad(batch)
            accumulated = gradients if accumulated is None else tree_map(
                lambda total, current: total + current,
                accumulated,
                gradients,
            )
            mx.eval(accumulated, *(loss_metrics.values() if breakdown else (loss,)))
            values = loss_metrics if breakdown else {"loss": loss}
            for name, value in values.items():
                metric_sums[name] = metric_sums.get(name, 0.0) + float(value)

        accumulated = tree_map(lambda gradient: gradient / len(batches), accumulated)
        mx.eval(accumulated)
        if self._apply_step is not None:
            grad_norm = self._apply_step(accumulated, mx.array(multiplier, dtype=mx.float32))
        else:
            if hasattr(self.optimizer, "set_lr_multiplier"):
                self.optimizer.set_lr_multiplier(multiplier)
            else:
                self.optimizer.learning_rate = rate
            accumulated, grad_norm = clip_gradients(accumulated, self.config.grad_clip)
            self.optimizer.update(self.model, accumulated)
        mx.eval(self.model.parameters(), self.optimizer.state, grad_norm)

        metrics = {name: value / len(batches) for name, value in metric_sums.items()}
        metrics.update({"grad_norm": float(grad_norm), "learning_rate": rate})
        return metrics

    def train(self, *, log=print) -> list[dict[str, float]]:
        history = []
        started = time.perf_counter()
        for step_index in range(self.config.steps):
            logging = bool(self.config.log_every) and step_index % self.config.log_every == 0
            if self.config.grad_accumulation_steps <= 1:
                mtp_index = step_index % max(self.model.config.mtp_depth, 1)
                metrics = self.step(self.sample_batch(mtp_index), step_index, breakdown=logging)
            else:
                batches = []
                for microbatch_index in range(self.config.grad_accumulation_steps):
                    mtp_index = (
                        mtp_head_index(
                            step_index,
                            microbatch_index,
                            self.config.grad_accumulation_steps,
                            self.model.config.mtp_depth,
                        )
                        if self.model.config.mtp_depth
                        else 0
                    )
                    batches.append(self.sample_batch(mtp_index))
                metrics = self.accumulated_step(batches, step_index, breakdown=logging)
            metrics["step"] = step_index
            history.append(metrics)
            if self.config.log_every and step_index % self.config.log_every == 0:
                elapsed = time.perf_counter() - started
                parts = " ".join(
                    f"{name}={metrics[name]:.4f}"
                    for name in ("loss", "hard_ce", "logits_kl", "mtp_ce", "grad_norm")
                    if name in metrics
                )
                log(f"step {step_index:>6} {parts} lr={metrics['learning_rate']:.2e} {elapsed:.1f}s")
        return history

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(
            str(path / "model.safetensors"), dict(tree_flatten(self.model.parameters()))
        )
        # TernaryBLTConfig is a slots dataclass, so it has no __dict__.
        (path / "config.json").write_text(json.dumps(asdict(self.model.config), indent=2, default=str))
        (path / "training_config.json").write_text(json.dumps(asdict(self.config), indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the ternary BLT student in MLX, from raw bytes or a cached teacher."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--corpus", nargs="+", help="Raw byte files to train on from scratch.")
    source.add_argument("--teacher-cache", help="Directory written by TeacherCacheWriter.")
    parser.add_argument("--seq-len", type=int, default=512, help="Sequence length when using --corpus.")
    parser.add_argument(
        "--entropy-model",
        help="safetensors of a trained MLXByteEntropyModel to patch with. "
        "Without it a --corpus run falls back to fixed-width patches.",
    )
    parser.add_argument("--output", default="checkpoints/blt-mlx")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--fallback-learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--hard-ce", type=float, default=1.0)
    parser.add_argument("--logits-kl", type=float, default=1.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--grad-accumulation-steps", type=int, default=1)
    parser.add_argument("--mtp-depth", type=int, default=0)
    parser.add_argument("--mtp-loss-coef", type=float, default=0.3)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mud-eight-bit", action="store_true", help="Store MUD momentum in int8.")
    parser.add_argument("--mud-master-dtype", choices=["float32", "float16", "bfloat16"], default="float16")
    parser.add_argument(
        "--mud-block-size",
        type=int,
        default=MUD_BLOCK_SIZE,
        help="Row block for MUD whitening. Unset means the whole matrix, which is ~26x slower.",
    )
    parser.add_argument("--local-dim", type=int, default=256)
    parser.add_argument("--global-dim", type=int, default=512)
    parser.add_argument("--decoder-dim", type=int, default=256)
    parser.add_argument("--patch-size", type=int, default=4)
    parser.add_argument("--mid-fixed-scale", type=float, default=None, help="Experimental; see TernaryBLTConfig.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    config = TernaryBLTConfig(
        local_dim=args.local_dim,
        global_dim=args.global_dim,
        decoder_dim=args.decoder_dim,
        patch_size=args.patch_size,
        mtp_depth=args.mtp_depth,
        mid_fixed_scale=args.mid_fixed_scale,
    )
    mx.random.seed(args.seed)

    patcher = None
    if args.teacher_cache:
        source = TeacherCache(args.teacher_cache)
        coverage = source.coverage(np.arange(min(len(source), 64)))
        print(f"teacher cache: {len(source)} sequences, top-{source.meta.top_k}, coverage {coverage:.4f}")
        if coverage < 0.99:
            print(
                f"  warning: top-{source.meta.top_k} keeps only {coverage:.3f} of the teacher's mass; "
                "the KL target is visibly not the teacher's distribution. Re-dump with a larger top_k."
            )
        if config.vocab_size != source.meta.vocab_size:
            raise ValueError(
                f"student vocab {config.vocab_size} != cached teacher vocab {source.meta.vocab_size}"
            )
    else:
        source = ByteCorpus(args.corpus, seq_len=args.seq_len, offset=config.offset)
        print(
            f"corpus: {source.total_bytes / 1e6:.2f}MB over {len(args.corpus)} file(s), "
            f"{len(source)} sequences of {args.seq_len}"
        )
        if args.entropy_model:
            # Architecture and threshold ride in the sidecar, so no flags here
            # have to be kept in sync with how the patcher was trained.
            patcher = load_entropy_model(args.entropy_model, config)
            print(f"patcher: entropy model, threshold {patcher.default_threshold:.3f} nats")
        else:
            print(
                f"  warning: no --entropy-model, so patches are fixed at {config.patch_size} bytes. "
                "Entropy patching is what BLT's efficiency rests on; train one first."
            )

    model = MLXTernaryBLTModel(config)
    mx.eval(model.parameters())
    parameters = sum(v.size for _, v in tree_flatten(model.parameters()))
    print(f"student: {parameters / 1e6:.2f}M parameters")

    training = TrainingConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        fallback_learning_rate=args.fallback_learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        temperature=args.temperature,
        hard_ce=args.hard_ce,
        logits_kl=args.logits_kl,
        grad_clip=args.grad_clip,
        log_every=args.log_every,
        seed=args.seed,
        mud_block_size=args.mud_block_size,
        mud_eight_bit=args.mud_eight_bit,
        mud_master_dtype=args.mud_master_dtype,
        grad_accumulation_steps=args.grad_accumulation_steps,
        mtp_loss_coef=args.mtp_loss_coef,
    )
    trainer = MLXBLTTrainer(model, source, training, patcher=patcher)
    trainer.train()
    trainer.save(args.output)
    print(f"saved to {args.output}")


if __name__ == "__main__":
    main()
