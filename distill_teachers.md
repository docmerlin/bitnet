# Multi-Dictionary Base Teachers for Byte-Trie KL Distillation

Audited catalog (**as of December 2026**) of **open-weights, pre-RL base foundation models** spanning genuinely distinct tokenizer dictionaries, intended for BitLoom's Byte-Trie KL distillation pipeline ([hnet/distill.py](hnet/distill.py), [benchmarks/cache_distill_teacher.py](benchmarks/cache_distill_teacher.py)).

> **Policy (per [README.md](README.md)):** Open-weights teachers under permissive licenses only (Apache 2.0 / MIT prioritized). Do not distill Claude or any Anthropic model.

---

## Why Diverse Dictionaries + Pre-RL Base Models?

1. **Boundary staggering eliminates mid-token entropy blind spots:**
   In Byte-Trie KL (`project_bpe_topk_to_bytes`), a single tokenizer provides full top-K entropy at its token boundaries, while mid-token bytes only retain candidates sharing the observed prefix. Ensembling teachers with **different vocabulary sizes, merge tables, and tokenizer algorithms** (Byte-BPE vs Tekken vs SentencePiece) staggers boundaries across the exact same raw UTF-8 byte stream so `merge_distill_shards()` fills one teacher's mid-token blind spots with another's fresh token-boundary distributions.
2. **Pre-RL base checkpoints preserve calibrated entropy:**
   Post-training RL (RLHF, DPO, GRPO, Agentic RL) sharpens logits (mode collapse) and injects chat/refusal priors. Pre-RL base checkpoints retain rich, calibrated next-byte distributions across prose, math, code, and multilingual text — matching our validated `α=0.8, T=1.0` Byte-Trie KL setting ([todo.md](todo.md)).
3. **Important 2026 trend:** Several frontier labs stopped releasing `-Base` checkpoints on their newest late-2026 flagships (e.g., `Qwen4`, `GLM-5 / 5.4`, `Mistral-Large-4 / Small-4`, `Kimi-K2.5 / K3`, `MiMo-V2.6` are post-trained / RL-only). The table below explicitly tracks **both** the newest actual pre-RL base checkpoint and any newer RL-only release so nothing stale slips in unnoticed.

---

## Audited Catalog of Non-RL Open Base Models (Dec 2026)

*`256 GB Local` = extraction feasibility on an Apple Silicon M5 Ultra (256 GB unified memory).*

| Vocab Size | Tokenizer Family | Latest **Pre-RL Base** Checkpoint(s) | Params (Total / Active) | License | 256 GB Local? | Freshness / Newer RL-Only Release? |
|---:|---|---|---|---|---|---|
| **100,278** | Dolma-2 / cl100k BPE | `allenai/Olmo-3-1125-32B`, `allenai/Olmo-Hybrid-7B` | 32B dense; 7B hybrid | **Apache 2.0** | Easy (BF16 ~64 / ~14 GB) | **Current base** (`Olmo-3.1` is RL/SFT on the same `Olmo-3` base; `Olmo-Hybrid-7B` is early 2026) |
| **100,352** | Granite BPE | `ibm-granite/granite-4.1-30b-base`, `granite-4.1-8b-base` | 30B / 8B dense (15T tok) | **Apache 2.0** | Easy (BF16 ~60 / ~16 GB) | **Current base** (late-2026 `Granite 4.2` is post-trained on top of `4.1-base`) |
| **128,256** | Llama-3 / tiktoken BPE | `marin-community/marin-32b-base`, `HuggingFaceTB/SmolLM3-3B-Base` | 32B / 3B dense | **Apache 2.0** | Easy (BF16 ~64 GB) | **Current Apache-2.0 128K base** (no SmolLM4 / Llama-4 Apache base) |
| **129,280** | DeepSeek Byte-BPE | `deepseek-ai/DeepSeek-V4-Pro-Base`, `deepseek-ai/DeepSeek-V4-Flash-Base` | 1.6T/49B & ~284–292B/13B MoE | **MIT** | Flash 4-bit (~150 GB) / Cloud; Pro Cloud | **Latest 2026 frontier base** (replaces outdated V3.1/V3.2-Exp-Base) |
| **131,072** | Mistral **Tekken** | `mistralai/Mistral-Large-3-675B-Base-2512`, `Ministral-3-14B-Base-2512`, `Mistral-Small-3.1-24B-Base-2503` | 675B/41B MoE; 14B & 24B dense | **Apache 2.0** | 14B/24B BF16; 675B Cloud | **Latest Mistral base** (`Mistral-Large-4` & `Small-4` in 2026 are unified RL/instruct-only, no `-Base`) |
| **131,072** | Tekken-derived multiling. BPE | `swiss-ai/Apertus-v1.5-70B-base`, `Apertus-v1.5-8B-base` | 70B / 8B dense (262K ctx) | **Apache 2.0** *(gated AUP)* | Fits BF16 (~140 GB) | **Latest mid/late-2026 base** (replaces v1 `Apertus-70B-base`) |
| **131,072** | NVIDIA Byte-BPE | `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-Base-BF16`, `Super-120B-A12B-Base-BF16`, `Nano-30B-A3B-Base-BF16` | 550B/55B, 120B/12B, 30B/3B MoE (Mamba+Attn) | NVIDIA Open Model | 30B BF16; 120B 8-bit (~125 GB); 550B Cloud | **Latest 2026 Nemotron base** (20T tokens, 1M ctx) |
| **151,552** | GLM **SentencePiece** | `zai-org/GLM-4.5-Base`, `zai-org/GLM-4.5-Air-Base` | 355B/32B & 106B/12B MoE | **MIT** | Air 8-bit (~110 GB) / BF16 (~212 GB) | **Aging (mid-2025 base)** — `GLM-4.6/4.7/5/5.4` are post-trained/RL-only (no `-Base` released) |
| **151,936** | Qwen3 Byte-BPE | `Qwen/Qwen3-Coder-Next-Base`, `Qwen/Qwen3-235B-A22B-Base` | 80B/3B & 235B/22B MoE | **Apache 2.0** | 80B BF16 (~160 GB); 235B 4-bit (~125 GB) | **Latest 2026 code base** (`Coder-Next-Base`); general Qwen moved to `248,320` vocab in Qwen3.5/4 |
| **152,576** | MiMo BPE | `XiaomiMiMo/MiMo-V2-Flash-Base` | 309B / 15B MoE | **MIT** | 4-bit (~160 GB) or Cloud | **Latest MiMo base** (`MiMo-V2.6-Pro-RL / Flash-RL` are RL-only) |
| **157,184** | Bailing / Ling BPE | `inclusionAI/Ling-2.6-flash-base`, `inclusionAI/Ling-2.6-1T-base` | 104–107B/7.4B & 1T/63B MoE (hybrid linear) | **MIT** | Flash 8-bit (~110 GB) / BF16 (~210 GB); 1T Cloud | **Latest 2026 Ling base** (replaces outdated Ling-2.0) |
| **160,000** | Moonshot BPE | `moonshotai/Kimi-K2-Base` | 1T / 32B MoE | Modified MIT | Cloud | **Aging (mid-2025 base)** — `Kimi-K2.5` & `Kimi-K3` (2.8T) have no `-Base` checkpoint |
| **200,192** | Custom multi-stage pretok. | `arcee-ai/Trinity-Large-Base`, `Trinity-Nano-Base` | 398B/13B MoE (17T tok) | OpenMDW-1.1 | 4-bit (~200 GB) or Cloud | **Current 2026 base** |
| **248,320** | **Qwen3.5 / 4** Expanded BPE | `Qwen/Qwen3.5-35B-A3B-Base`, `Qwen/Qwen3.5-9B-Base` | 35B/3B MoE; 9B dense | **Apache 2.0** | Easy (BF16 ~70 / ~18 GB) | **Latest Qwen base** (Dec 2026 `Qwen4-35B-A3B` & larger Qwen3.5 27B/122B/397B have no `-Base` yet) |
| **262,144** | **Gemma 4 SentencePiece** | `google/gemma-4-31B`, `google/gemma-4-26B-A4B`, `google/gemma-4-12B` | 31B dense; 26B/4B MoE | **Apache 2.0** *(ungated)* | Easy (BF16 ~62 / ~52 GB) | **Latest 2026 base** (ungated Apache 2.0, SentencePiece!) |

*(Dropped `bigcode/starcoder2-15b` from active recommendations: early-2024 checkpoint under OpenRAIL-M, superseded in code quality by `Qwen/Qwen3-Coder-Next-Base`.)*

---

## Recommended 2026 Multi-Dictionary Ensembles

### 1. Best Local-Only Ensemble on M5 Ultra 256 GB (All Fresh 2026 Bases, 100% Apache 2.0 / MIT, BF16 / 8-bit)

Five orthogonal dictionaries (`100K → 131K → 157K → 248K → 262K`) mixing **Byte-BPE + Tekken + SentencePiece** and **dense + sparse MoE + hybrid linear**:

1. **`ibm-granite/granite-4.1-30b-base`** (`100,352` Granite BPE, 30B dense, Apache 2.0, 15T tokens) — *or* **`allenai/Olmo-3-1125-32B`** (`100,278` Dolma BPE, fully open data)
2. **`swiss-ai/Apertus-v1.5-70B-base`** (`131,072` Tekken-derived BPE, 70B dense, Apache 2.0) — *or* **`mistralai/Ministral-3-14B-Base-2512`** / `Mistral-Small-3.1-24B-Base-2503` (faster, ungated)
3. **`inclusionAI/Ling-2.6-flash-base`** (`157,184` Bailing BPE, ~107B/7.4B MoE, MIT — huge 2026 upgrade over Ling-2.0 & GLM-4.5-Air-Base; very fast 7.4B active!)
4. **`Qwen/Qwen3.5-35B-A3B-Base`** (`248,320` Qwen3.5 BPE, 35B/3B MoE, Apache 2.0 — optionally add **`Qwen/Qwen3-Coder-Next-Base`** at `151,936` for heavy code)
5. **`google/gemma-4-31B`** (`262,144` **SentencePiece**, 31B dense, Apache 2.0 — maximizes tokenizer-algorithm diversity against the BPE teachers above)

*(Bonus local wild-card: `deepseek-ai/DeepSeek-V4-Flash-Base` at `129,280` MIT fits at 4-bit ~150 GB on 256 GB Mac, or run BF16/FP8 cheaply on cloud!)*

### 2. Best Frontier Cloud Ensemble (~$100–$300 on rented 8×H200/B200, All Fresh 2026 Bases, Apache 2.0 / MIT)

Prefill-only top-64 logit extraction (no autoregressive decode → very high tok/s):

1. **`deepseek-ai/DeepSeek-V4-Pro-Base`** (`129,280` DeepSeek BPE, 1.6T / 49B MoE, **MIT**) — *or* `DeepSeek-V4-Flash-Base` (292B/13B, much cheaper per byte)
2. **`mistralai/Mistral-Large-3-675B-Base-2512`** (`131,072` **Tekken**, 675B / 41B MoE, **Apache 2.0**)
3. **`inclusionAI/Ling-2.6-1T-base`** (`157,184` Bailing BPE, 1T / 63B MoE, **MIT**)
4. Paired with local **`google/gemma-4-31B`** (`262,144` **SentencePiece**, Apache 2.0) and/or **`arcee-ai/Trinity-Large-Base`** (`200,192`, 398B/13B MoE).

---

## Multi-Dictionary Extraction & Ensembling Workflow

Every teacher slices the exact same corpus into canonical UTF-8 byte windows (`slice_utf8_windows` + `align_projected_bytes_to_target`), so shards from Byte-BPE, Tekken, and SentencePiece models always align byte-for-byte:

```bash
# 1. Extract one uint8-compressed shard per teacher (identical --corpus-dir, --bytes-per-domain, --window-bytes)
mlx-lm-python benchmarks/cache_distill_teacher.py \
  --teacher ibm-granite/granite-4.1-30b-base \
  --corpus-dir runs/corpora/bitloom_mix_v1 \
  --bytes-per-domain 5000000 --window-bytes 1024 --context-bytes 256 \
  --out runs/distill/granite41_30b.npz

mlx-lm-python benchmarks/cache_distill_teacher.py \
  --teacher inclusionAI/Ling-2.6-flash-base \
  --corpus-dir runs/corpora/bitloom_mix_v1 \
  --bytes-per-domain 5000000 --window-bytes 1024 --context-bytes 256 \
  --out runs/distill/ling26_flash.npz

mlx-lm-python benchmarks/cache_distill_teacher.py \
  --teacher google/gemma-4-31B \
  --corpus-dir runs/corpora/bitloom_mix_v1 \
  --bytes-per-domain 5000000 --window-bytes 1024 --context-bytes 256 \
  --out runs/distill/gemma4_31b.npz

# 2. Ensemble across heterogeneous dictionaries in universal 256-byte space
./bin/python benchmarks/cache_distill_teacher.py \
  --merge-shards runs/distill/granite41_30b.npz runs/distill/ling26_flash.npz runs/distill/gemma4_31b.npz \
  --weights 0.3 0.35 0.35 \
  --out runs/distill/ensemble_3dict.npz

# 3. Train BitLoom with validated T=1.0, alpha=0.8 Byte-Trie KL
./bin/python -m hnet.mlx_train \
  --distill-shard runs/distill/ensemble_3dict.npz \
  --distill-alpha 0.8 --distill-temperature 1.0
```
