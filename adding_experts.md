# Adding Cold Experts & Private Engrams to a Frozen BitLoom Model

This document explains the architectural mechanics, mathematical phenomena, failure modes, and empirically verified recipes for expanding a **frozen** BitLoom base model with new domain-specific **ReLU-Field MoE (RFMoE) experts** and **private Engram memory adapters** — without catastrophic forgetting on previously learned domains.

All measurements below come directly from controlled experiments in:
- `benchmarks/exp_bitloom_phase4_extensible.py` (55.85M 3-stage BitLoom + French Wikipedia)
- `benchmarks/ab_rfmoe_engram.py` (~11.3M 3-stage Mamba-3 BitLoom: pretraining + French append + gate-type sweep)
- `hnet/mlx_main.py` (`append_bitloom_rfmoe_experts`)

---

## 1. Why BitLoom Supports Zero-Forgetting Modular Expansion

Standard top-$k$ MoE models use a **central softmax router** over all $E$ experts:

$$p_e(x) = \frac{\exp(r_e(x))}{\sum_{j=1}^E \exp(r_j(x))}$$

Adding expert $E+1$ changes the denominator for *every* existing expert, immediately perturbing outputs on all previously learned domains even before training begins.

BitLoom's **RFMoE** replaces the central softmax router with **independent self-gating experts**:

$$y(x) = \sum_{e=1}^{E} g_e(x) \cdot f_e(x), \qquad g_e(x) = \operatorname{ReLU}\!\big(s_e(x) - b_e\big)$$

Because the gates are additive and unnormalized (no cross-expert denominator):
1. **Exact zero-perturbation cold append:** Appending new experts $E+1 \dots E+k$ with zero-initialized output projections (`w_down = 0`, `val_proj = 0`) or sufficiently high bias $b_e$ produces a **bit-exact `0.0000` output difference** on the frozen base model at step 0.
2. **Exact base preservation:** Freezing 100% of existing parameters (`freeze_existing=True` in `append_bitloom_rfmoe_experts`) guarantees **0 base parameters mutate** during domain training.
3. **Post-training precision/recall dial ($\Delta b$):** Because `ReLU(score - b)` has a true zero dead zone, shifting the appended experts' biases upward by $\Delta b$ after training lets you smoothly trade off new-domain gain against old-domain drift — all the way down to exact `+0.0000` drift when `score <= b + Δb` on base inputs.

---

## 2. Phenomenon 1: Why ~15% Negative-Domain Replay Is Mandatory

### The Self-Gating Collapse Trap
When you freeze the base model and train appended RFMoE experts on **100% new-domain data** (e.g., 100% French Wikipedia), a subtle failure occurs:
- Because there is **no central softmax competition**, each new expert's gate $s_e(x)$ only ever sees positive examples (French) during training.
- On 100% French batches, the optimizer receives **zero gradient telling $s_e(x)$ to stay small on English, Math, or Code**.
- Consequently, the gate weights grow generically large in norm — the new expert fires indiscriminately on *every* domain, injecting French-tuned FFN outputs into English/Math/Code and causing severe forgetting (`+0.1667 bpb` old-domain drift at $\Delta b = 0$).

### How 15% Negative-Domain Replay Fixes It
Mix **~85% new-domain batches + ~15% base-domain ("negative") replay**, while keeping the base model **100% frozen**:
- On the 15% English/Math/Code replay tokens, the frozen base experts **already predict the next byte well**.
- Whenever a newly appended French expert accidentally fires on an English/Math/Code token, it perturbs a good base prediction and **increases cross-entropy loss**.
- Backpropagation through that replay loss supplies an automatic **contrastive suppression gradient** that pushes $s_e(x_{\text{old}})$ *down*, while the 85% French loss pushes $s_e(x_{\text{new}})$ *up*.

### Measured Proof (Phase 4: 55.85M Frozen Base, `E=8 -> 10`, `400` Steps = `6.55 MB`)
*(Frozen base: French `2.987 bpb`, Old Text/Math/Code `1.473 bpb`; `0 / 538` base params mutated.)*

| Training Mix | Operating Point | French Gain (BPB) | Old Drift (BPB) | Selectivity (`fire_fr / fire_old`) |
| --- | --- | --- | --- | --- |
| **Arm A: 100% French (0% replay)** | `Δb = 0.0` | `-0.102` | **`+0.1667`** *(severe)* | ~1.0× |
| | `Δb = 15.0` | `-0.050` | `+0.0026` | `3.02×` (`21.7% / 7.2%`) |
| **Arm B: 85% French + 15% Old replay** | `Δb = 0.0` | **`-0.102`** | **`+0.0110`** *(15× less drift)* | — |
| | `Δb = 6.0` | **`-0.087`** *(+74% more gain at equal drift)* | `+0.0028` | — |
| | `Δb = 11.0` | **`-0.046`** | **`+0.0001`** *(zero forgetting)* | **`4.36×`** (`14.5% / 3.3%`) |
| | `Δb = 15.0` | — | **`+0.0000`** | **`14.90×`** (`5.9% / 0.4%`) |

---

## 3. Phenomenon 2: Private Engrams Help Cold Appends (Even Though They're Neutral in Pretraining)

### Why Per-Expert Engrams Are Neutral During General Pretraining
In a controlled pretraining A/B (`benchmarks/ab_rfmoe_engram.py`, Part A, `9.83 MB` Text/Math/Code, `~11.3M` BitLoom-3S `R=1`, strictly parameter-matched `262K` Core Engram table):

| Pretraining Arm | Params | Mid Val (`4.9 MB`) | Final Val (`9.8 MB`) (T / M / C) | Speed | Peak RAM |
| --- | --- | --- | --- | --- | --- |
| **`baseline_shared`** *(1 shared Core L0 table)* | `11.20M` | `2.735` | **`2.538`** (`2.251 / 2.797 / 2.567`) | **`74.2 KB/s`** | `1.18 GiB` |
| `per_expert_private` *(32 private tables)* | `11.43M` | `2.716` *(-0.019)* | **`2.538`** (`2.246 / 2.800 / 2.567`) | `71.8 KB/s` | `1.20 GiB` |
| `shared_per_expert_gate` *(shared table + gates)* | `11.44M` | `2.734` | **`2.537`** (`2.255 / 2.794 / 2.564`) | `71.0 KB/s` | `1.24 GiB` |

During from-scratch pretraining, splitting one shared Engram table into $L \times E$ small tables causes:
1. **Hash-table fragmentation & Zipf skew:** Hot Zipf experts receive ~50–80% of tokens and overflow their tiny buckets, while cold experts get sparse updates and duplicate common n-grams (`" the "`, `"return "`).
2. **Chunk-pooling dilution:** Inside the 3-stage core, each chunk pools `~15.6` raw bytes together, smearing out sharp byte lookups (the same reason shared Stage-0 Byte N-Grams `#1` gave `-0.142 bpb` while Core L0 `#2` only added `-0.004` to `-0.008 bpb`).

### Why Private Engrams Are a Huge Win on Frozen-Base Cold Appends
When you **freeze the base model** and append a brand-new language or domain (e.g., French, Rust, medical terminology):
- The base model's Stage-0 and Core Engram tables are **frozen** — they cannot store new French byte n-grams (`" les "`, `"tion"`, `"avec"`, `"était"`, UTF-8 accented pairs).
- Without a private Engram, the newly appended RFMoE FFN matrices have to waste their capacity memorizing raw spelling and lexical idioms instead of higher-level structure.
- Attaching a small **private Engram (`262K` params)** to the cold append gives the new domain dedicated O(1) lexical memory with zero collisions against English/Math/Code!

---

## 4. Phenomenon 3: Where to Place the Private Cold Engram

We tested four placements of the exact same `262K`-param private French Engram on the frozen `baseline_shared` base (`French = 4.211 bpb`, `Old = 2.538 bpb`, `4.10 MB` of 85% French + 15% Old replay):

1. **Inside the Core (`cold_rfmoe_core_engram`, gated by cold experts' `gate_stack[8:10]`):**
   - *Pros:* Cleanly shares the cold RFMoE experts' threshold gate — at `Δb = 2.0`, retained **`2.54×` more French gain (`+0.274` vs `+0.108`)** than `cold_rfmoe_only` at tiny Old drift (`+0.0031`), and dropped cleanly to `+0.0000` drift at `Δb ≥ 4.0`.
   - *Limitation:* Operates **after `15.6×` H-Net chunking**, so pooling ~15.6 bytes per chunk smears sharp byte-level spellings and caps max French gain at `+0.374`.
2. **At Raw `embed_bytes` (`cold_rfmoe_stage0_engram`, before Stage-0 Mamba-3):**
   - *Pros:* Operates at **raw byte rate** (`+0.591` French gain at `Δb = 0.0`, `+58%` higher than core-only!).
   - *Flaw:* At `embed_bytes`, the hidden state only sees **1 raw byte** (+ local n-gram). A single byte like `'e'`, `' '` or `"ent"` occurs in both English and French, so the gate has **no sentence context** to separate domains.
3. **Post-Stage-0 Encoder (`cold_s0_enc_relu_engram`, after Stage-0's 2 Mamba-3 encoder layers):**
   - *Pros:* Raw byte rate **plus** multi-byte causal context → raw French gain jumped to **`+0.792 bpb`**.
   - *Flaw:* Because it injects *before* H-Net's 3 frozen dynamic chunking stages, any accidental output on English/Math/Code perturbs the frozen boundary routers and amplifies through the whole U-Net (`+0.2087` Old drift at `Δb = 0.0`).
4. **Post-Stage-0 Decoder (`cold_s0_dec_*`, right after Stage-0 Mamba-3 decoder, before `output_norm -> output_head`) — OPTIMAL:**
   - **Raw byte rate** (zero `15.6×` chunk-pooling smear → crisp French n-gram memory).
   - **Richest causal context in the entire model** (all 3 H-Net stages + inner PaTH/RFMoE core + Stage-0 Mamba-3 decoder have already run), so `h_dec` effortlessly distinguishes French from English, Math, and Python.
   - **Zero frozen-router disruption:** Sitting right before `output_norm` prevents any perturbation from altering frozen H-Net chunk boundaries — immediately cutting Old drift in **half** vs. post-encoder while achieving higher French gain (`+0.843` vs `+0.792` under identical L2 gating).

---

## 5. Phenomenon 4: Gate Geometry — Why Signed Hyperplanes Crush Sigmoid and Unsigned L2 Norms for Cold Adapters

This is the single most important design finding from our experiments. Even with optimal placement (`h_dec`), **the mathematical form of the gate determines whether you get clean separation or catastrophic leakage.**

### A. Why `sigmoid(w · h + b)` Fails Permanently
$$\sigma(z) = \frac{1}{1 + e^{-z}} \in (0, 1)$$
`sigmoid` is **strictly positive everywhere** — it never reaches `0.0`. Even when the gate is 95–98% confident the input is Python code, it still leaks `0.02–0.05 × val_proj(mem)` into the residual stream. In our experiment, `cold_rfmoe_stage0_engram` (`sigmoid`) remained permanently stuck at **`+0.0269` Old drift** even when all cold RFMoE experts were completely shut off (`Δb = 9.0`).

**Rule:** Never use `sigmoid` for modular/cold experts or cold Engram adapters.

### B. Why Unsigned L2 Norm `ReLU(‖A · norm(h)‖ - b)` Struggles on Binary Domain Isolation
$$g_{\text{L2}}(h) = \operatorname{ReLU}\!\big(\|A \cdot \operatorname{RMSNorm}(h)\|_2 - b\big)$$
Notice the geometry:
- An L2 norm $\|z\|_2$ is **always non-negative ($\ge 0$)**. You can *never* push Old domains below zero!
- To silence the adapter on English, Math, and Code while firing on French, $A \in \mathbb{R}^{r \times D}$ must squeeze the entire 3-domain base manifold into its **nullspace** ($\|A h_{\text{old}}\|_2 \approx 0$).
- Worse, if training starts with small $b = 0.01$, then $\|A h\|_2 > 0.01$ on **100% of both French and Old tokens**. Because the ReLU never clips Old tokens during training, $A$ grows large norms everywhere (`score ≈ 7–10` on both domains) and relies on `val_proj` to approximately cancel out on the 15% replay.
- **Measured consequence (`cold_s0_dec_relu_engram`):** Massive raw French gain (`+0.843` at `Δb = 0`), **but terrible selectivity** — even after shifting `Δb = +6.0`, the adapter still fired on **72% of Old tokens** (`s0_fire = 97% French / 72% Old`), leaking `+0.0078` Old drift.

### C. Why Signed Hyperplane `ReLU(w · norm(h) - b)` Dominates Cold-Domain Isolation
$$g_{\text{signed}}(h) = \operatorname{ReLU}\!\big(w^\top \operatorname{RMSNorm}(h) - b\big)$$

```
   Unsigned L2 Norm ||A·h|| >= 0              Signed Hyperplane w·h in (-inf, +inf)

       Old + French crammed >= 0               Old pushed < 0         French pushed > 0
     0 |---[Old]---[French]--->               <---[Old]---|---[b]---[French]--->
       ^                                                  0
   Cannot go negative; hard to                     Exact 0.0 via ReLU DURING
   separate without nullspace!                     training; clean Δb threshold!
```

- A single learned vector $w \in \mathbb{R}^D$ slices the normalized hidden space in half: **French on the `+` side**, **English/Math/Code on the `−` side**.
- Because the entire `−` half-space evaluates to **exact `0.0` via ReLU *during training itself*** (especially with a small positive `init_bias`, e.g. `b = 0.25`), the 15% Old-domain replay gradients immediately push English, Math, and Python across the hyperplane into strictly negative scores (`w · h_old < 0`).
- Sliding the scalar threshold `b += Δb` at deployment smoothly sweeps the precision/recall frontier all the way to **`0% / 0%` firing and exact `+0.0000` Old drift**.

---

## 6. Complete Measured Part B Comparison (`benchmarks/ab_rfmoe_engram.py`)

*(Frozen 11.20M BitLoom-3S base: `French = 4.211 bpb`, `Old = 2.538 bpb`; `250` steps = `4.10 MB` of 85% French + 15% Old replay; `0` base parameters mutated across all arms.)*

| Arm (Mechanism & Gate) | Trainable | Low-Drift Sweet Spot (`~0.0003–0.004` Old drift) | Matched-Drift (`~0.015–0.018` Old drift) | Deep Cold (`Δb ≥ 4.0`) |
| --- | --- | --- | --- | --- |
| `cold_rfmoe_only` *(+2 RFMoE experts only)* | `1.64M` | `Δb=2.0`: Fr **`+0.108`**, Old `+0.0008` | `Δb=0.0`: Fr **`+0.375`**, Old `+0.0178` | `+0.0000` drift |
| `cold_rfmoe_core_engram` *(Core Engram, shared L2 RFMoE gate)* | `1.97M` | `Δb=2.0`: Fr **`+0.274`** *(2.54×)*, Old `+0.0031` | `Δb=0.0`: Fr **`+0.374`**, Old `+0.0161` | `+0.0000` drift |
| `cold_rfmoe_stage0_engram` *(naive `sigmoid` on `embed_bytes`)* | `1.91M` | *never reaches low drift* | `Δb=0.0`: Fr `+0.591`, Old `+0.0412` | **stuck at `+0.0269`** |
| `cold_s0_enc_relu_engram` *(unsigned L2 `ReLU` post-S0 enc)* | `2.18M` | `Δb=6.0`: Fr `+0.141`, Old `+0.0026` (`61%/34%`) | `Δb=0.0`: Fr `+0.792`, Old `+0.2087` | `Δb=6.0`: `+0.0026` |
| `cold_s0_dec_relu_engram` *(unsigned L2 `ReLU` post-S0 dec)* | `2.18M` | `Δb=6.0`: Fr `+0.266`, Old `+0.0078` (`97%/72%`) | `Δb=0.0`: Fr **`+0.843`**, Old `+0.1011` | `Δb=6.0`: `+0.0078` |
| **`cold_s0_dec_signed_engram`** *(**signed `ReLU(w·norm(h_dec)-b)`**)* | `2.18M` | **`Δb=1.5`: Fr `+0.371` *(3.4×)*, Old `+0.0042` (`85%/9%` = `9.4×` sel)**<br>**`Δb=2.0`: Fr `+0.139`, Old `+0.0003` (`21%/2%` = `10.5×` sel)** | **`Δb=0.5`: Fr `+0.467`, Old `+0.0148`**<br>**`Δb=0.0`: Fr `+0.483`, Old `+0.0180`** | **`0%/0%` fire, exact `+0.0000` drift** |

### Highlights
- At **`Δb = 1.5`**, `cold_s0_dec_signed_engram` achieved the **same French learning (`+0.371`) as wide-open `cold_rfmoe_only` (`+0.375`)** while cutting Old-domain drift by **`4.2×`** (`+0.0042` vs `+0.0178`), with **`9.4×` fire selectivity** (`85%` French vs `9%` Old).
- At **`Δb = 2.0`**, it beat `cold_rfmoe_only` (`+0.139` vs `+0.108` French gain) with **`2.7×` less drift** (`+0.0003` vs `+0.0008`) and **`10.5×` selectivity** (`21%` vs `2%`).
- At **`Δb ≥ 3.0`**, it shut off completely to **`0.00 / 0.00` firing** and exact **`+0.0000` drift**.

---

## 7. Gate Selection Guide: Which Gate to Use Where

| Component | Recommended Gate | Why |
| --- | --- | --- |
| **Base Pretrained RFMoE Experts** *(multi-topic generalists)* | **Unsigned L2 norm** `ReLU(‖A·norm(h)‖ - b)` + Zipfian bias controller | Hot base experts handle many unrelated syntactic/semantic clusters at once; a rank-$r$ subspace (`r = 16–64`) is much more expressive than a single 1D hyperplane. |
| **Cold-Appended Domain RFMoE Experts** *(one-vs-rest specialist)* | **Thresholded ReLU** (prefer **signed hyperplane** `ReLU(w·norm(h) - b)` for binary domain routing, or L2 `ReLU` trained with 15% replay + elevated `Δb`) | Needs sharp separation between 1 new domain vs. all frozen base domains, with exact `0.0` shutoff on base inputs. |
| **Cold-Appended Private Engram Adapter** *(new language / codebase vocab)* | **Contextual signed hyperplane** `ReLU(w·norm(h_dec) - b)` placed **post-Stage-0 decoder** | Combines raw byte-rate n-gram sharpness, richest model context, zero frozen H-Net router disruption, `~10×` domain selectivity, and exact `+0.0000` shutoff. |
| **Any Cold/Modular Adapter** | **NEVER `sigmoid`** | Strictly positive everywhere; permanently leaks old-domain drift and cannot be zeroed via bias shift. |

---

## 8. Production Checklist for Adding a New Domain to a Frozen BitLoom

1. **Freeze 100% of the base model** (`append_bitloom_rfmoe_experts(model, count=2, freeze_existing=True)`). Snapshot all non-transient base tensors and assert `0` mutations after training.
2. **Attach a private post-Stage-0 decoder Engram** with a **signed hyperplane gate** `ReLU(w·norm(h_dec) - b)` (`init_bias ≈ 0.25–0.5`, `val_proj = 0` for exact `0.0` step-0 parity) if the new domain introduces new vocabulary, scripts, or idioms (e.g., French, Rust, medical/legal jargon).
3. **Train with ~85% new-domain + ~15% base-domain negative replay** (never 100% new-domain!). Disable the Zipfian bias controller during cold append (`rfmoe_bias_controller=False`) so base biases never move and appended gates learn contrastive separation.
4. **Sweep the cold-tier bias shift `Δb`** on held-out new-domain vs. base-domain validation splits to pick your exact Pareto operating point (typically `Δb ≈ 1.5–2.0` for signed Stage-0 Engram adapters and `Δb ≈ 6–11` for L2-gated cold RFMoE experts).
5. **Verify streaming parity & cold offloading:** Because inactive cold experts and closed `ReLU(score - b) == 0` Stage-0 Engram adapters contribute exact `0.0`, cold weights and private Engram tables can remain tiered in RAM/mmap until triggered.
