"""Experimental ternary masked token-block diffusion (separate from DiffusionBlocks).

Clean prefix positions use causal attention. Active block positions see the whole
prefix and each other. Only clean, causal representations enter the prefix cache.

Positions: RoPE on queries/keys (default), not PaTH-FoX like the main BitNet model.
PaTH as implemented is causal: key j < query i is transformed by the product of
H_s = I - beta_s w_s w_s^T over the tokens between them, and the FoX gate decays
toward the past. A j > i direction is definable (each H_s is symmetric, so the
reversed product needs no inverse; the gate sum is symmetric), but it is not built:
the Metal kernel solves only the lower-triangular (causal) system, all_blocks_loss
would need transforms that cross from the clean stream into the noisy one, and
in-block transforms would come from [MASK] inputs that change every denoise step.
RoPE is relative, works in both directions, and needs none of that. If token diffusion becomes the main path, the planned hybrid is PaTH on
the clean causal prefix, the block placed at the prefix-end PaTH position, and RoPE
for order inside the block. `positions="learned"` keeps the original absolute
embeddings; old v1 checkpoints load as learned. Learned absolute positions tie the
model to where blocks sat in training (a block trained only at 992-1023 failed at a
96-token prompt; benchmarks/2026-10-29-token-diffusion-debug.md).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from mlx_model import MLXBitNetConfig, MLXHBitLinear


@dataclass(frozen=True)
class BlockDiffusionConfig:
    vocab_size: int = 258
    hidden_size: int = 256
    num_heads: int = 8
    intermediate_size: int = 512
    num_layers: int = 4
    token_block_size: int = 32
    max_seq_len: int = 1024
    positions: str = "rope"  # "rope" or "learned"; see module docstring

    def __post_init__(self):
        if min(v for v in asdict(self).values() if isinstance(v, int)) < 1:
            raise ValueError("all model dimensions must be positive")
        if self.positions not in ("rope", "learned"):
            raise ValueError("positions must be 'rope' or 'learned'")
        if self.hidden_size % self.num_heads:
            raise ValueError("hidden_size must be divisible by num_heads")
        if self.token_block_size >= self.max_seq_len:
            raise ValueError("token_block_size must be smaller than max_seq_len")

    @property
    def mask_id(self):
        # Input-only ID: never a valid output class.
        return self.vocab_size


def attention_mask(length: int, prefix_length: int, offset: int = 0):
    """Additive mask for queries after a cached causal prefix of `offset` tokens."""
    q = mx.arange(offset, offset + length)[:, None]
    k = mx.arange(offset + length)[None, :]
    allowed = (k <= q) | ((q >= prefix_length) & (k >= prefix_length))
    return mx.where(allowed, 0.0, -float("inf"))


class DiffusionLayer(nn.Module):
    def __init__(self, config: BlockDiffusionConfig):
        super().__init__()
        self.heads = config.num_heads
        self.width = config.hidden_size // config.num_heads
        self.rope = config.positions == "rope"
        quant = MLXBitNetConfig(hidden_size=config.hidden_size,
                                num_attention_heads=config.num_heads, use_hadamard=False)
        self.attn_norm = nn.RMSNorm(config.hidden_size)
        self.ffn_norm = nn.RMSNorm(config.hidden_size)
        self.qkv = MLXHBitLinear(config.hidden_size, 3 * config.hidden_size, quant)
        self.out = MLXHBitLinear(config.hidden_size, config.hidden_size, quant)
        self.up = MLXHBitLinear(config.hidden_size, config.intermediate_size, quant)
        self.gate = MLXHBitLinear(config.hidden_size, config.intermediate_size, quant)
        self.down = MLXHBitLinear(config.intermediate_size, config.hidden_size, quant)

    def __call__(self, x, mask, cache=None, offset=0, split=None):
        """`offset`: absolute position of x[:, 0]. `split`: x is two sequences that
        both start at position 0 (all_blocks_loss's noisy|clean halves)."""
        batch, length, hidden = x.shape
        qkv = self.qkv(self.attn_norm(x)).reshape(batch, length, 3, self.heads, self.width)
        q, k, v = [qkv[:, :, i].transpose(0, 2, 1, 3) for i in range(3)]
        if self.rope:
            def rope(t, start):
                return mx.fast.rope(t, self.width, traditional=False, base=10000.0,
                                    scale=1.0, offset=start)
            if split is None:
                q, k = rope(q, offset), rope(k, offset)
            else:
                q, k = [mx.concatenate([rope(t[:, :, :split], 0), rope(t[:, :, split:], 0)], axis=2)
                        for t in (q, k)]
        if cache is not None:
            k = mx.concatenate([cache[0], k], axis=2)
            v = mx.concatenate([cache[1], v], axis=2)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.width**-0.5, mask=mask)
        x = x + self.out(out.transpose(0, 2, 1, 3).reshape(batch, length, hidden))
        norm = self.ffn_norm(x)
        x = x + self.down(nn.silu(self.gate(norm)) * self.up(norm))
        return x, (k, v)


class TernaryBlockDiffusion(nn.Module):
    def __init__(self, config: BlockDiffusionConfig):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size + 1, config.hidden_size)
        if config.positions == "learned":
            self.position = nn.Embedding(config.max_seq_len, config.hidden_size)
        self.layers = [DiffusionLayer(config) for _ in range(config.num_layers)]
        self.norm = nn.RMSNorm(config.hidden_size)
        self.head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def __call__(self, tokens, prefix_length: int, cache=None):
        offset = 0 if cache is None else cache[0][0].shape[2]
        length = tokens.shape[1]
        if not 0 <= prefix_length <= offset + length:
            raise ValueError("invalid prefix_length")
        if length < 1 or offset + length > self.config.max_seq_len:
            raise ValueError("sequence exceeds model context or is empty")
        x = self.embedding(tokens)
        if self.config.positions == "learned":
            x = x + self.position(mx.arange(offset, offset + length))
        mask = attention_mask(length, prefix_length, offset)
        updated = []
        for i, layer in enumerate(self.layers):
            x, kv = layer(x, mask, None if cache is None else cache[i], offset)
            updated.append(kv)
        return self.head(self.norm(x)), updated


def corrupt_block(targets, mask_id: int):
    """Uniform mask-rate mixture, including fully masked examples (10%)."""
    rate = mx.random.uniform(shape=(targets.shape[0], 1))
    rate = mx.where(mx.random.uniform(shape=rate.shape) < 0.1, 1.0, rate)
    masked = mx.random.uniform(shape=targets.shape) < rate
    return mx.where(masked, mask_id, targets), masked


def masked_loss(model, clean, prefix_length, corrupted, masked):
    inputs = mx.concatenate([clean[:, :prefix_length], corrupted], axis=1)
    logits, _ = model(inputs, prefix_length)
    losses = nn.losses.cross_entropy(logits[:, prefix_length:], clean[:, prefix_length:])
    # This is a masked reconstruction objective, not a perplexity estimator/ELBO.
    return mx.sum(losses * masked) / mx.maximum(mx.sum(masked), 1)


def all_blocks_mask(length: int, block: int):
    """BD3-LM-style mask over [noisy x_t | clean x]: noisy blocks see themselves
    and earlier clean blocks; clean tokens stay causal, matching the cached prefix."""
    i = mx.arange(2 * length)
    noisy, pos = i < length, i % length
    nq, nk, pq, pk = noisy[:, None], noisy[None, :], pos[:, None], pos[None, :]
    bq, bk = pq // block, pk // block
    allowed = ((nq & nk & (bq == bk)) | (nq & ~nk & (bk < bq))
               | (~nq & ~nk & (pk <= pq)))
    return mx.where(allowed, 0.0, -float("inf"))


def corrupt_all_blocks(clean, block: int, mask_id: int):
    """Independent mask rate per block, as corrupt_block applies per sequence."""
    batch, length = clean.shape
    if length % block:
        raise ValueError("sequence length must be a multiple of token_block_size")
    corrupted, masked = corrupt_block(clean.reshape(-1, block), mask_id)
    return corrupted.reshape(batch, length), masked.reshape(batch, length)


def all_blocks_loss(model, clean, corrupted, masked):
    """Masked loss on every block in one 2L pass, instead of only the final block."""
    length = clean.shape[1]
    x = model.embedding(mx.concatenate([corrupted, clean], axis=1))
    if model.config.positions == "learned":
        x = x + model.position(mx.concatenate([mx.arange(length), mx.arange(length)]))
    mask = all_blocks_mask(length, model.config.token_block_size)
    for layer in model.layers:
        x, _ = layer(x, mask, split=length)
    logits = model.head(model.norm(x[:, :length]))
    losses = nn.losses.cross_entropy(logits, clean)
    return mx.sum(losses * masked) / mx.maximum(mx.sum(masked), 1)


def generate(model, prompt, max_new_tokens=128, denoise_steps=8, eos_id=None):
    """Greedy confidence unmasking; accepted tokens stay fixed within a block.

    Return full token sequence and measured work. Denoising caches are discarded;
    committed blocks are recomputed causally before extending the prefix cache.
    """
    if not prompt or max_new_tokens < 0 or denoise_steps < 1:
        raise ValueError("need a nonempty prompt, nonnegative length, and positive steps")
    if len(prompt) + max_new_tokens > model.config.max_seq_len:
        raise ValueError("prompt plus requested output exceeds max_seq_len")
    tokens = list(prompt)
    stats = {"denoise_forwards": 0, "commit_forwards": 0, "generated_tokens": 0}
    started = time.perf_counter()
    cache = None
    if max_new_tokens:
        _, cache = model(mx.array([tokens]), len(tokens))
        mx.eval(cache)
    while len(tokens) < len(prompt) + max_new_tokens:
        length = min(model.config.token_block_size, len(prompt) + max_new_tokens - len(tokens))
        active = mx.full((1, length), model.config.mask_id, dtype=mx.int32)
        for step in range(min(denoise_steps, length)):
            logits, _ = model(active, len(tokens), cache)
            log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            candidates = mx.argmax(log_probs, axis=-1)
            confidence = mx.max(log_probs, axis=-1)
            confidence = mx.where(active == model.config.mask_id, confidence, -float("inf"))
            # Exactly ceil(L/S) cumulative positions accepted per step, even on ties.
            steps = min(denoise_steps, length)
            count = math.ceil(length * (step + 1) / steps) - math.ceil(length * step / steps)
            order = mx.argsort(-confidence, axis=-1)
            ranks = mx.argsort(order, axis=-1)
            active = mx.where((ranks < count) & (active == model.config.mask_id), candidates, active)
            mx.eval(active)
            stats["denoise_forwards"] += 1
        block = active[0].tolist()
        if eos_id is not None and eos_id in block:
            tokens.extend(block[:block.index(eos_id) + 1])
            break
        tokens.extend(block)
        if len(tokens) < len(prompt) + max_new_tokens:
            _, cache = model(active, len(tokens), cache)
            mx.eval(cache)
            stats["commit_forwards"] += 1
    stats["generated_tokens"] = len(tokens) - len(prompt)
    stats["seconds"] = time.perf_counter() - started
    stats["tokens_per_second"] = stats["generated_tokens"] / max(stats["seconds"], 1e-9)
    return tokens, stats


class ByteTokenizer:
    bos_id, eos_id = 256, 257

    def __len__(self):
        return 258

    def encode(self, text, max_length=None):
        tokens = list(text.encode("utf-8"))
        return tokens if max_length is None else tokens[:max_length]

    def decode(self, tokens):
        return bytes(t for t in tokens if t < 256).decode("utf-8", errors="replace")


def make_tokenizer(kind, vocab_size=32768):
    if kind == "byte":
        return ByteTokenizer()
    from tokenizer.hierarchical_tokenizer import HierarchicalTokenizer
    return HierarchicalTokenizer(max_patch_size=8, vocab_size_target=vocab_size)


def save_checkpoint(directory, model, tokenizer_kind, tokenizer_vocab_size, step):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model.save_weights(str(directory / "model.safetensors"))
    (directory / "config.json").write_text(json.dumps({
        "format": "ternary-token-block-diffusion-v1", "model": asdict(model.config),
        "tokenizer": tokenizer_kind, "tokenizer_vocab_size": tokenizer_vocab_size,
        "step": step,
    }, indent=2))


def load_checkpoint(directory):
    directory = Path(directory)
    saved = json.loads((directory / "config.json").read_text())
    if saved["format"] != "ternary-token-block-diffusion-v1":
        raise ValueError("not a token-block diffusion checkpoint")
    # v1 checkpoints predate RoPE and were all trained with learned positions.
    model = TernaryBlockDiffusion(BlockDiffusionConfig(**{"positions": "learned", **saved["model"]}))
    model.load_weights(str(directory / "model.safetensors"))
    tokenizer = make_tokenizer(saved["tokenizer"], saved["tokenizer_vocab_size"])
    if len(tokenizer) != model.config.vocab_size:
        raise ValueError("checkpoint tokenizer vocabulary mismatch")
    return model, tokenizer


def evaluate(model, corpus, batches=10, batch_size=4):
    """Held-out reconstruction quality at several corruption levels, not AR PPL."""
    length = min(model.config.max_seq_len, corpus.size)
    width = model.config.token_block_size
    if length <= width or batches < 1 or batch_size < 1:
        raise ValueError("need positive batches/batch_size and corpus longer than a block")
    metrics = {}
    for rate in (0.25, 0.5, 1.0):
        total_loss = mx.array(0.0, dtype=mx.float32)
        correct = mx.array(0, dtype=mx.int32)
        count = mx.array(0, dtype=mx.int32)
        for _ in range(batches):
            prefix = int(mx.random.randint(1, length - width + 1).item())
            starts = mx.random.randint(0, corpus.size - prefix - width + 1, (batch_size, 1))
            clean = corpus[starts + mx.arange(prefix + width)[None, :]]
            targets = clean[:, prefix:]
            masked = mx.random.uniform(shape=targets.shape) < rate
            corrupted = mx.where(masked, model.config.mask_id, targets)
            logits, _ = model(mx.concatenate([clean[:, :prefix], corrupted], axis=1), prefix)
            logits = logits[:, prefix:]
            losses = nn.losses.cross_entropy(logits, targets)
            total_loss = total_loss + mx.sum(losses.astype(mx.float32) * masked)
            correct = correct + mx.sum(((mx.argmax(logits, axis=-1) == targets) & masked).astype(mx.int32))
            count = count + mx.sum(masked.astype(mx.int32))
        mx.eval(total_loss, correct, count)
        n = int(count.item())
        metrics[str(rate)] = {"masked_ce": float(total_loss.item()) / max(n, 1),
                              "masked_accuracy": int(correct.item()) / max(n, 1), "masked_tokens": n}
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("--text", type=Path, required=True, help="Local UTF-8 training corpus")
    train.add_argument("--output-dir", type=Path, required=True)
    train.add_argument("--tokenizer", choices=("byte", "hierarchical"), default="hierarchical")
    train.add_argument("--vocab-size", type=int, default=32768)
    for name, default in [("hidden-size", 256), ("num-heads", 8), ("intermediate-size", 512),
                          ("num-layers", 4), ("token-block-size", 32), ("max-seq-len", 1024),
                          ("steps", 1000), ("batch-size", 4)]:
        train.add_argument("--" + name, type=int, default=default)
    train.add_argument("--learning-rate", type=float, default=3e-4)
    gen = sub.add_parser("generate")
    gen.add_argument("--checkpoint", type=Path, required=True)
    gen.add_argument("--prompt", required=True)
    gen.add_argument("--max-new-tokens", type=int, default=128)
    gen.add_argument("--denoise-steps", type=int, default=8)
    val = sub.add_parser("evaluate")
    val.add_argument("--checkpoint", type=Path, required=True)
    val.add_argument("--text", type=Path, required=True, help="Separate held-out UTF-8 corpus")
    val.add_argument("--batches", type=int, default=10)
    val.add_argument("--batch-size", type=int, default=4)
    for command in (train, gen, val):
        command.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    mx.random.seed(args.seed)
    if args.command in {"generate", "evaluate"}:
        model, tokenizer = load_checkpoint(args.checkpoint)
        model.eval()
        if args.command == "evaluate":
            corpus = mx.array([tokenizer.bos_id] + tokenizer.encode(args.text.read_text(), max_length=None) + [tokenizer.eos_id])
            print(json.dumps(evaluate(model, corpus, args.batches, args.batch_size), indent=2))
            return
        prompt = tokenizer.encode(args.prompt, max_length=None) or [tokenizer.bos_id]
        tokens, stats = generate(model, prompt, args.max_new_tokens, args.denoise_steps, tokenizer.eos_id)
        print(tokenizer.decode(tokens))
        print(json.dumps(stats))
        return
    if args.steps < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("steps, batch-size, and learning-rate must be positive")
    tokenizer = make_tokenizer(args.tokenizer, args.vocab_size)
    config = BlockDiffusionConfig(vocab_size=len(tokenizer), **{
        key: getattr(args, key) for key in ("hidden_size", "num_heads", "intermediate_size",
                                           "num_layers", "token_block_size", "max_seq_len")})
    corpus = mx.array([tokenizer.bos_id] + tokenizer.encode(args.text.read_text(), max_length=None) + [tokenizer.eos_id])
    if corpus.size < config.token_block_size + 1:
        parser.error("corpus must contain more than token-block-size tokens")
    model = TernaryBlockDiffusion(config)
    optimizer = optim.AdamW(learning_rate=args.learning_rate)
    loss_grad = nn.value_and_grad(model, masked_loss)
    for step in range(1, args.steps + 1):
        # Vary prefix length, matching arbitrary prompt and final-block lengths.
        length = min(config.max_seq_len, corpus.size)
        prefix = int(mx.random.randint(1, length - config.token_block_size + 1).item())
        block_len = int(mx.random.randint(1, config.token_block_size + 1).item())
        total = prefix + block_len
        starts = mx.random.randint(0, corpus.size - total + 1, (args.batch_size, 1))
        clean = corpus[starts + mx.arange(total)[None, :]]
        corrupted, masked = corrupt_block(clean[:, prefix:], config.mask_id)
        loss, grads = loss_grad(model, clean, prefix, corrupted, masked)
        optimizer.update(model, grads)
        mx.eval(loss, model.parameters(), optimizer.state)
        if step == 1 or step % 10 == 0:
            print(json.dumps({"step": step, "masked_ce": loss.item()}), flush=True)
    save_checkpoint(args.output_dir, model, args.tokenizer, args.vocab_size, args.steps)


if __name__ == "__main__":
    main()
