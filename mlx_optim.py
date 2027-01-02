"""MLX implementation of cautious MUD with 8-bit cautious Lion fallback."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

from training.token_progress import momentum_warmup


QUANT_BLOCK_SIZE = 2048
MASTER_DTYPES = {
    "float32": mx.float32,
    "float16": mx.float16,
    "bfloat16": mx.bfloat16,
    "bf16_sr": mx.bfloat16,
}

# The same grid handles a single rectangular RHS and a batch of them.
# Each SIMD group owns eight columns through all row blocks, as in PaTH.
_RECTANGULAR_LOWER_SOLVE = mx.fast.metal_kernel(
    name="mud_rectangular_lower_solve",
    input_names=["matrix", "rhs", "diagonal_epsilon"],
    output_names=["solution"],
    header="#include <metal_simdgroup_matrix>\n",
    source=r"""
        using Frag = simdgroup_float8x8;
        constexpr ulong M = ROWS, N = COLS;
        constexpr uint blocks = (M + 7) / 8;
        constexpr bool cache = M <= 1024;
        // Eight FP32 columns use 32 bytes per row. Beyond 32 KiB we
        // reload our own output pairs. No lane reads another lane's stores.
        threadgroup float2 solved[cache ? blocks * 32 : 1];

        ulong batch = threadgroup_position_in_grid.y;
        auto L = matrix + batch * M * M;
        auto B = rhs + batch * M * N;
        auto X = solution + batch * M * N;

        // Each Apple 8x8 fragment lane holds two adjacent columns.
        uint lane = thread_index_in_simdgroup;
        uint r = ((lane >> 1) & 3) + ((lane >> 2) & 4);
        uint c = ((lane & 1) << 1) + ((lane >> 1) & 4);
        uint col = threadgroup_position_in_grid.x * 8 + c;

        for (uint i = 0; i < blocks; ++i) {
            uint row = i*8 + r;
            bool valid = M % 8 == 0 || row < M;
            // Pad the final diagonal tile with identity, all other tails with zero.
            float d = valid ? L[row*M + row] + float(diagonal_epsilon) : 1.0f;
            float coeff[7];
            #pragma clang loop unroll(full)
            for (uint k = 0; k < 7; ++k)
                coeff[k] = valid && k < r ? L[row*M + i*8 + k] : 0;

            Frag acc;
            #pragma clang loop unroll(full)
            for (uint v = 0; v < 2; ++v)
                acc.thread_elements()[v] = valid && (N % 8 == 0 || col+v < N)
                    ? B[row*N + col+v] : 0;

            // Subtract previously solved tiles: B_i - sum_j L_ij X_j.
            for (uint j = 0; j < i; ++j) {
                Frag a, x;
                #pragma clang loop unroll(full)
                for (uint v = 0; v < 2; ++v) {
                    a.thread_elements()[v] = valid ? -L[row*M + j*8 + c+v] : 0;
                    x.thread_elements()[v] = cache ? solved[j*32 + lane][v]
                        : (N % 8 == 0 || col+v < N ? X[(j*8+r)*N + col+v] : 0);
                }
                simdgroup_multiply_accumulate(acc, a, x, acc);
            }

            // Forward substitution within the tile. Keep the column-pair
            // bits (0 and 3) and select the pivot row for each shuffle.
            float2 y = float2(acc.thread_elements()[0], acc.thread_elements()[1]);
            #pragma clang loop unroll(full)
            for (uint k = 0; k < 7; ++k) {
                ushort pivot = (lane & 9) | ((k & 3) << 1) | ((k & 4) << 2);
                float2 z = simd_shuffle(y / d, pivot);
                y = fma(-coeff[k], z, y);
            }
            y /= d;
            if (cache) solved[i*32 + lane] = y;
            if (valid) {
                if (N % 8 == 0 || col < N) X[row*N + col] = y.x;
                if (N % 8 == 0 || col+1 < N) X[row*N + col+1] = y.y;
            }
        }
    """,
)

_FUSED_MUD_MOMENTUM = mx.fast.metal_kernel(
    name="fused_mud_momentum",
    input_names=["gradient", "previous_q", "previous_scale", "momentum_value"],
    output_names=["direction", "next_q", "next_scale"],
    source=r"""
        uint lane = thread_position_in_threadgroup.x;
        uint block = thread_position_in_grid.y;
        uint size = gradient_shape[0] * gradient_shape[1];
        float momentum = float(momentum_value);
        ulong base = ulong(block) * BLOCK_SIZE;

        threadgroup float values[BLOCK_SIZE];
        threadgroup float maxima[256];
        float local_max = 0.0f;
        for (uint offset = lane; offset < BLOCK_SIZE; offset += 256) {
            ulong index = base + offset;
            // Volatile preserves separate-operation rounding instead of contracting
            // into FMAs, keeping optimizer state bit-identical to the native path.
            volatile float previous = index < size
                ? float(previous_q[index]) * previous_scale[block]
                : 0.0f;
            volatile float value = momentum * previous;
            value = index < size ? value + float(gradient[index]) : 0.0f;
            values[offset] = value;
            local_max = max(local_max, abs(value));
        }
        maxima[lane] = local_max;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128; stride > 0; stride >>= 1) {
            if (lane < stride) maxima[lane] = max(maxima[lane], maxima[lane + stride]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float scale = max(maxima[0], 1e-8f) / 127.0f;
        if (lane == 0) next_scale[block] = scale;
        for (uint offset = lane; offset < BLOCK_SIZE; offset += 256) {
            ulong index = base + offset;
            float value = values[offset];
            next_q[index] = char(clamp(rint(value / scale), -127.0f, 127.0f));
            volatile float decayed = momentum * value;
            if (index < size) direction[index] = float(gradient[index]) + decayed;
        }
    """,
)

_BF16_STOCHASTIC_ROUND = mx.fast.metal_kernel(
    name="bf16_stochastic_round",
    input_names=["x", "sr_seed"],
    output_names=["out"],
    source=r"""
        ulong idx = thread_position_in_grid.x;
        if (idx >= SIZE) return;
        uint h = uint(idx) ^ (sr_seed[0] * 0x9E3779B9u + 0x7F4A7C15u);
        h ^= h >> 16;
        h *= 0x85EBCA6Bu;
        h ^= h >> 13;
        h *= 0xC2B2AE35u;
        h ^= h >> 16;
        uint bits = as_type<uint>(x[idx]);
        uint abs_bits = bits & 0x7FFFFFFFu;
        // Skip Inf/NaN and max-finite boundary so carry never overflows to Inf.
        uint rounded = (abs_bits < 0x7F7F0000u)
            ? ((bits + (h & 0xFFFFu)) & 0xFFFF0000u)
            : bits;
        out[idx] = T_OUT(as_type<float>(rounded));
    """,
)

_FUSED_CLION_BF16_SR = mx.fast.metal_kernel(
    name="fused_clion_bf16_sr",
    input_names=["param", "gradient", "prev_q", "prev_scale", "lr_betas", "sr_seed"],
    output_names=["next_param", "next_q", "next_scale"],
    source=r"""
        uint lane = thread_position_in_threadgroup.x;
        uint block = threadgroup_position_in_grid.y;
        ulong base = ulong(block) * BLOCK_SIZE;
        float lr = lr_betas[0];
        float beta1 = lr_betas[1];
        float beta2 = lr_betas[2];
        uint seed = sr_seed[0];
        float pscale = prev_scale[block];

        threadgroup uint tg_active[256];
        threadgroup uint tg_agree[256];
        threadgroup float tg_max[256];
        threadgroup float g_buf[BLOCK_SIZE];
        threadgroup float m_buf[BLOCK_SIZE];
        threadgroup char u_buf[BLOCK_SIZE];

        uint local_act = 0u;
        for (uint off = lane; off < BLOCK_SIZE; off += 256) {
            ulong idx = base + off;
            float g = (idx < SIZE) ? float(gradient[idx]) : 0.0f;
            g_buf[off] = g;
            if (g != 0.0f) local_act += 1u;
        }
        tg_active[lane] = local_act;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128; s > 0; s >>= 1) {
            if (lane < s) tg_active[lane] += tg_active[lane + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        uint active_cnt = tg_active[0];

        // Fast skip for untouched cold embedding/Engram blocks:
        // preserves exact param and momentum with zero dequant/quant/SR math.
        if (active_cnt == 0u && (SPARSE_MOM || pscale == 0.0f)) {
            if (lane == 0) next_scale[block] = pscale;
            for (uint off = lane; off < BLOCK_SIZE; off += 256) {
                ulong idx = base + off;
                next_q[idx] = prev_q[idx];
                if (idx < SIZE) next_param[idx] = param[idx];
            }
            return;
        }

        uint local_agree = 0u;
        float local_max = 0.0f;
        for (uint off = lane; off < BLOCK_SIZE; off += 256) {
            ulong idx = base + off;
            float g = g_buf[off];
            float m_prev = (idx < SIZE) ? (float(prev_q[idx]) * pscale) : 0.0f;
            char u_sign = 0;
            if (g != 0.0f) {
                float c = beta1 * m_prev + (1.0f - beta1) * g;
                u_sign = (c > 0.0f) ? 1 : ((c < 0.0f) ? -1 : 0);
                if (float(u_sign) * g > 0.0f) {
                    local_agree += 1u;
                } else {
                    u_sign = 0;
                }
            }
            u_buf[off] = u_sign;
            float m_next;
            if (idx >= SIZE) {
                m_next = 0.0f;
            } else if (SPARSE_MOM && g == 0.0f) {
                m_next = m_prev;
            } else {
                m_next = beta2 * m_prev + (1.0f - beta2) * g;
            }
            m_buf[off] = m_next;
            local_max = max(local_max, abs(m_next));
        }
        tg_agree[lane] = local_agree;
        tg_max[lane] = local_max;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128; s > 0; s >>= 1) {
            if (lane < s) {
                tg_agree[lane] += tg_agree[lane + s];
                tg_max[lane] = max(tg_max[lane], tg_max[lane + s]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float c_scale = (active_cnt > 0u) ? (float(active_cnt) / max(float(tg_agree[0]), 1.0f)) : 0.0f;
        float nscale = max(tg_max[0], 1e-8f) / 127.0f;
        if (lane == 0) next_scale[block] = nscale;
        float inv_nscale = 1.0f / nscale;

        for (uint off = lane; off < BLOCK_SIZE; off += 256) {
            ulong idx = base + off;
            next_q[idx] = char(clamp(rint(m_buf[off] * inv_nscale), -127.0f, 127.0f));
            if (idx < SIZE) {
                char u_s = u_buf[off];
                if (u_s == 0) {
                    next_param[idx] = param[idx];
                } else {
                    float w_next = float(param[idx]) - lr * (float(u_s) * c_scale);
                    uint h = uint(idx) ^ (seed * 0x9E3779B9u + 0x7F4A7C15u);
                    h ^= h >> 16;
                    h *= 0x85EBCA6Bu;
                    h ^= h >> 13;
                    h *= 0xC2B2AE35u;
                    h ^= h >> 16;
                    uint bits = as_type<uint>(w_next);
                    uint abs_bits = bits & 0x7FFFFFFFu;
                    uint rounded = (abs_bits < 0x7F7F0000u)
                        ? ((bits + (h & 0xFFFFu)) & 0xFFFF0000u)
                        : bits;
                    next_param[idx] = T_PARAM(as_type<float>(rounded));
                }
            }
        }
    """,
)


def bf16_stochastic_round(x: mx.array, seed: mx.array) -> mx.array:
    """Unbiased FP32 -> BF16 stochastic rounding via stateless SplitMix32 on Metal."""
    size = int(x.size)
    if size == 0:
        return x.astype(mx.bfloat16)
    tg = min(256, max(32, ((size + 31) // 32) * 32))
    grid_x = ((size + tg - 1) // tg) * tg
    return _BF16_STOCHASTIC_ROUND(
        inputs=[x.astype(mx.float32), seed.astype(mx.uint32)],
        template=[("SIZE", size), ("T_OUT", mx.bfloat16)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[mx.bfloat16],
    )[0]


def _fused_clion_bf16_sr(
    parameter: mx.array,
    gradient: mx.array,
    prev_q: mx.array,
    prev_scale: mx.array,
    learning_rate: mx.array,
    sr_seed: mx.array,
    *,
    beta1: float,
    beta2: float,
    sparse_momentum: bool,
) -> tuple[mx.array, mx.array, mx.array]:
    blocks = int(prev_q.shape[0])
    size = int(parameter.size)
    lr_betas = mx.concatenate(
        [
            learning_rate.reshape(1).astype(mx.float32),
            mx.array([float(beta1), float(beta2)], dtype=mx.float32),
        ],
        axis=0,
    )
    return _FUSED_CLION_BF16_SR(
        inputs=[
            parameter,
            gradient,
            prev_q,
            prev_scale,
            lr_betas,
            sr_seed.astype(mx.uint32),
        ],
        template=[
            ("T_PARAM", parameter.dtype),
            ("BLOCK_SIZE", QUANT_BLOCK_SIZE),
            ("SIZE", size),
            ("SPARSE_MOM", bool(sparse_momentum)),
        ],
        grid=(256, blocks, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[parameter.shape, prev_q.shape, prev_scale.shape],
        output_dtypes=[parameter.dtype, mx.int8, mx.float32],
    )


def lower_solve(matrix: mx.array, rhs: mx.array, diagonal_epsilon: float = 0.0) -> mx.array:
    """Solve (tril(matrix) + diagonal_epsilon * I) X = rhs in FP32."""
    if rhs.ndim not in (2, 3) or matrix.shape != (*rhs.shape[:-1], rhs.shape[-2]):
        raise ValueError("expected [M, M] and [M, N] with an optional matching batch dimension")
    rows, columns = rhs.shape[-2:]
    batches = rhs.shape[0] if rhs.ndim == 3 else 1
    return _RECTANGULAR_LOWER_SOLVE(
        inputs=[matrix.astype(mx.float32), rhs.astype(mx.float32), _as_float32_array(diagonal_epsilon)],
        template=[("ROWS", rows), ("COLS", columns)],
        grid=(32 * ((columns + 7) // 8), batches, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[rhs.shape],
        output_dtypes=[mx.float32],
    )[0]


def mud_decorrelate(
    update: mx.array,
    passes: int = 1,
    eps: float = 1e-8,
    block_size: int | None = None,
) -> mx.array:
    """Triangular whitening of a matrix-valued momentum update.

    Tall matrices are transposed first so the cheaper axis is whitened. That
    leaves the neuron (output) axis uneven for ``[out, in]`` with ``out > in``;
    a stateless per-neuron re-normalise was tried (``mud-neuron-norm``) and
    regressed val CE on a small A/B, so it was removed rather than left as a
    dead flag.
    """
    if update.ndim not in (2, 3):
        raise ValueError("mud_decorrelate expects a 2D or 3D matrix")
    if passes < 1:
        raise ValueError("passes must be positive")
    if block_size is not None and block_size < 1:
        raise ValueError("block_size must be positive")
    original_dtype = update.dtype
    q = update.astype(mx.float32)

    if q.ndim == 3:
        e, r0, c0 = q.shape
        transposed = r0 > c0
        if transposed:
            q = q.swapaxes(-1, -2)
        rows, cols = q.shape[1], q.shape[2]
        bs = rows if block_size is None else block_size

        def finish_3d(whitened: mx.array) -> mx.array:
            result = whitened.swapaxes(-1, -2) if transposed else whitened
            return result.astype(original_dtype)

        if rows >= bs and rows % bs == 0:
            blocks = q.reshape(-1, bs, cols)
            for _ in range(passes):
                blocks = blocks / (mx.linalg.norm(blocks, axis=2, keepdims=True) + eps)
                gram = blocks @ blocks.swapaxes(-1, -2)
                blocks = lower_solve(gram, blocks, eps)
                blocks = blocks / (mx.linalg.norm(blocks, axis=2, keepdims=True) + eps)
            return finish_3d(blocks.reshape(e, rows, cols))

        parts = []
        for start in range(0, rows, bs):
            block = q[:, start : start + bs, :]
            for _ in range(passes):
                block = block / (mx.linalg.norm(block, axis=2, keepdims=True) + eps)
                gram = block @ block.swapaxes(-1, -2)
                block = lower_solve(gram, block, eps)
                block = block / (mx.linalg.norm(block, axis=2, keepdims=True) + eps)
            parts.append(block)
        return finish_3d(mx.concatenate(parts, axis=1) if len(parts) > 1 else parts[0])

    transposed = q.shape[0] > q.shape[1]
    if transposed:
        q = q.T

    def finish(whitened: mx.array) -> mx.array:
        result = whitened.T if transposed else whitened
        return result.astype(original_dtype)

    block_size = q.shape[0] if block_size is None else block_size
    if q.shape[0] > block_size and q.shape[0] % block_size == 0:
        blocks = q.reshape(-1, block_size, q.shape[1])
        for _ in range(passes):
            blocks = blocks / (mx.linalg.norm(blocks, axis=2, keepdims=True) + eps)
            gram = blocks @ blocks.swapaxes(-1, -2)
            blocks = lower_solve(gram, blocks, eps)
            blocks = blocks / (mx.linalg.norm(blocks, axis=2, keepdims=True) + eps)
        return finish(blocks.reshape(q.shape))
    blocks = []
    for start in range(0, q.shape[0], block_size):
        block = q[start : start + block_size]
        for _ in range(passes):
            block = block / (mx.linalg.norm(block, axis=1, keepdims=True) + eps)
            gram = block @ block.T
            block = lower_solve(gram, block, eps)
            block = block / (mx.linalg.norm(block, axis=1, keepdims=True) + eps)
        blocks.append(block)
    return finish(mx.concatenate(blocks, axis=0) if len(blocks) > 1 else blocks[0])


def cautious_mask(update: mx.array, gradient: mx.array) -> mx.array:
    mask = update * gradient > 0
    active = gradient != 0
    if update.ndim >= 3:
        scale = (
            mx.sum(active.astype(mx.float32), axis=(-2, -1), keepdims=True)
            / mx.maximum(mx.sum(mask.astype(mx.float32), axis=(-2, -1), keepdims=True), 1.0)
        ).astype(update.dtype)
    else:
        scale = (
            mx.sum(active.astype(mx.float32))
            / mx.maximum(mx.sum(mask.astype(mx.float32)), 1.0)
        ).astype(update.dtype)
    return update * mask.astype(update.dtype) * scale


def cautious_decay(update: mx.array, parameter: mx.array) -> mx.array:
    """Coordinates where decay would fight the update, as a 0/1 mask.

    Cautious Weight Decay (modded-nanogpt records 43 and 50): only shrink a
    coordinate when the step is already moving it toward zero. Note the mask is
    update-vs-*parameter*, not the update-vs-gradient sign test in
    :func:`cautious_mask` -- different question, so it needs its own mask.

    ``update`` is the descent direction as applied, i.e. the parameter moves by
    ``-lr * update``, so ``update * parameter > 0`` means the step is already
    shrinking that coordinate.
    """
    return (update * parameter > 0).astype(update.dtype)


def quantize_blockwise(tensor: mx.array, block_size: int = QUANT_BLOCK_SIZE):
    flat = tensor.astype(mx.float32).reshape(-1)
    padding = (-flat.size) % block_size
    if padding:
        flat = mx.concatenate((flat, mx.zeros((padding,), dtype=flat.dtype)))
    blocks = flat.reshape(-1, block_size)
    scale = mx.maximum(mx.max(mx.abs(blocks), axis=1, keepdims=True), 1e-8) / 127.0
    quantized = mx.clip(mx.round(blocks / scale), -127, 127).astype(mx.int8)
    return quantized, mx.squeeze(scale, axis=1)


def dequantize_blockwise(quantized: mx.array, scale: mx.array, shape: tuple[int, ...]):
    size = math.prod(shape)
    return (quantized.astype(mx.float32) * scale[:, None]).reshape(-1)[:size].reshape(shape)


def _as_float32_array(value: float | mx.array) -> mx.array:
    """Compile-safe scalar: Python float or mx.array → float32 array."""
    if isinstance(value, mx.array):
        return value.astype(mx.float32)
    return mx.array(float(value), dtype=mx.float32)


def _fused_mud_momentum(
    gradient: mx.array,
    previous_q: mx.array,
    previous_scale: mx.array,
    momentum: float | mx.array,
):
    blocks = previous_q.shape[0]
    return _FUSED_MUD_MOMENTUM(
        inputs=[gradient, previous_q, previous_scale, _as_float32_array(momentum)],
        template=[("BLOCK_SIZE", QUANT_BLOCK_SIZE)],
        grid=(256, blocks, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[gradient.shape, previous_q.shape, previous_scale.shape],
        output_dtypes=[mx.float32, mx.int8, mx.float32],
    )


class MUD(optim.Optimizer):
    def __init__(
        self,
        learning_rate: float,
        momentum: float = 0.95,
        passes: int = 1,
        weight_decay: float = 0.0,
        block_size: int | None = None,
        eight_bit: bool = False,
        master_dtype: str = "float16",
        cautious_weight_decay: bool = True,
        max_row_rms: float | None = None,
    ):
        super().__init__()
        if master_dtype not in MASTER_DTYPES:
            raise ValueError(f"Unsupported master dtype: {master_dtype}")
        if max_row_rms is not None and float(max_row_rms) <= 0.0:
            raise ValueError(f"max_row_rms must be positive or None, got {max_row_rms}")
        self._maybe_schedule("learning_rate", learning_rate)
        # Live coefficient: Python float or mx.array (warmup under mx.compile).
        self.momentum = momentum
        self.passes = passes
        self.weight_decay = weight_decay
        self.block_size = block_size
        self.eight_bit = eight_bit
        self.master_dtype = master_dtype
        self.cautious_weight_decay = cautious_weight_decay
        self.max_row_rms = None if max_row_rms is None else float(max_row_rms)

    def init_single(self, parameter: mx.array, state: dict):
        if self.eight_bit and parameter.size >= QUANT_BLOCK_SIZE:
            blocks = (parameter.size + QUANT_BLOCK_SIZE - 1) // QUANT_BLOCK_SIZE
            state["momentum_buffer_q"] = mx.zeros((blocks, QUANT_BLOCK_SIZE), dtype=mx.int8)
            state["momentum_buffer_scale"] = mx.zeros((blocks,), dtype=mx.float32)
        else:
            state["momentum_buffer"] = mx.zeros(parameter.shape, dtype=mx.float32)
        if self.master_dtype == "bf16_sr":
            # Zero duplicate master copy: BF16 weights updated directly via stochastic rounding.
            state["sr_step"] = mx.zeros((1,), dtype=mx.uint32)
        else:
            state["master_parameter"] = parameter.astype(MASTER_DTYPES[self.master_dtype])

    def apply_single(self, gradient: mx.array, parameter: mx.array, state: dict):
        parameter_dtype = parameter.dtype
        gradient = gradient.astype(mx.float32)
        mom = _as_float32_array(self.momentum)
        use_eight_bit = self.eight_bit and parameter.size >= QUANT_BLOCK_SIZE
        fused_state = None
        if use_eight_bit and "momentum_buffer_q" in state:
            grad_2d = gradient.reshape(-1, gradient.shape[-1]) if gradient.ndim > 2 else gradient
            direction, next_q, next_scale = _fused_mud_momentum(
                grad_2d,
                state["momentum_buffer_q"],
                state["momentum_buffer_scale"],
                mom,
            )
            if gradient.ndim > 2:
                direction = direction.reshape(gradient.shape)
            fused_state = next_q, next_scale
        elif "momentum_buffer_q" in state:
            previous = dequantize_blockwise(
                state["momentum_buffer_q"],
                state["momentum_buffer_scale"],
                gradient.shape,
            )
        elif "momentum_buffer" in state:
            previous = state["momentum_buffer"]
        else:
            previous = mx.zeros(parameter.shape, dtype=mx.float32)
        if fused_state is None:
            momentum_buffer = mom * previous + gradient
            direction = gradient + mom * momentum_buffer
        update = mud_decorrelate(direction, self.passes, block_size=self.block_size)
        update = update * (0.2 * math.sqrt(max(parameter.shape[-2], parameter.shape[-1])))
        update = cautious_mask(update, gradient)
        if fused_state is not None:
            state["momentum_buffer_q"], state["momentum_buffer_scale"] = fused_state
            state.pop("momentum_buffer", None)
        elif use_eight_bit:
            state["momentum_buffer_q"], state["momentum_buffer_scale"] = quantize_blockwise(momentum_buffer)
            state.pop("momentum_buffer", None)
        else:
            state["momentum_buffer"] = momentum_buffer
            state.pop("momentum_buffer_q", None)
            state.pop("momentum_buffer_scale", None)
        learning_rate = self.learning_rate.astype(mx.float32)
        if self.master_dtype == "bf16_sr":
            master_f32 = parameter.astype(mx.float32)
        else:
            master_parameter = state.get("master_parameter", parameter.astype(MASTER_DTYPES[self.master_dtype]))
            master_f32 = master_parameter.astype(mx.float32)
        decay = learning_rate * self.weight_decay
        if self.cautious_weight_decay:
            decay = decay * cautious_decay(update, master_f32)
        next_master_f32 = master_f32 * (1.0 - decay) - learning_rate * update
        if self.max_row_rms is not None and next_master_f32.ndim >= 2:
            # Soft per-row RMS ceiling: preserves cautious update & cautious decay on
            # healthy rows while stopping runaway bilinear super-neurons from escaping.
            row_rms = mx.sqrt(
                mx.mean(next_master_f32 * next_master_f32, axis=-1, keepdims=True) + 1e-12
            )
            proj_scale = mx.minimum(
                mx.array(1.0, dtype=mx.float32),
                mx.array(self.max_row_rms, dtype=mx.float32) / row_rms,
            )
            next_master_f32 = next_master_f32 * proj_scale
        if self.master_dtype == "bf16_sr":
            state.pop("master_parameter", None)
            sr_step = state.get("sr_step", mx.zeros((1,), dtype=mx.uint32)) + mx.array([1], dtype=mx.uint32)
            state["sr_step"] = sr_step
            if parameter_dtype == mx.bfloat16 and mx.metal.is_available() and mx.default_device() == mx.gpu:
                return bf16_stochastic_round(next_master_f32, sr_step)
            return next_master_f32.astype(parameter_dtype)
        if self.master_dtype == "float16":
            next_master_f32 = mx.clip(next_master_f32, -65504.0, 65504.0)
        master_parameter = next_master_f32.astype(MASTER_DTYPES[self.master_dtype])
        state["master_parameter"] = master_parameter
        return master_parameter.astype(parameter_dtype)


class CLion(optim.Optimizer):
    def __init__(
        self,
        learning_rate: float,
        betas: tuple[float, float] = (0.95, 0.98),
        eight_bit: bool = True,
        master_dtype: str = "float32",
        sparse_momentum: bool = False,
    ):
        super().__init__()
        if master_dtype not in MASTER_DTYPES:
            raise ValueError(f"Unsupported master dtype: {master_dtype}")
        self._maybe_schedule("learning_rate", learning_rate)
        self.beta1, self.beta2 = betas
        self.eight_bit = eight_bit
        self.master_dtype = master_dtype
        self.sparse_momentum = bool(sparse_momentum)

    def _use_fused_bf16_sr(self, parameter: mx.array) -> bool:
        return (
            self.master_dtype == "bf16_sr"
            and self.eight_bit
            and parameter.size >= QUANT_BLOCK_SIZE
            and parameter.dtype == mx.bfloat16
            and mx.metal.is_available()
            and mx.default_device() == mx.gpu
        )

    def init_single(self, parameter: mx.array, state: dict):
        if self._use_fused_bf16_sr(parameter):
            state["sr_step"] = mx.zeros((1,), dtype=mx.uint32)
        else:
            state["master_parameter"] = parameter.astype(mx.float32)
        if self.eight_bit and parameter.size >= QUANT_BLOCK_SIZE:
            blocks = (parameter.size + QUANT_BLOCK_SIZE - 1) // QUANT_BLOCK_SIZE
            state["exp_avg_q"] = mx.zeros((blocks, QUANT_BLOCK_SIZE), dtype=mx.int8)
            state["exp_avg_scale"] = mx.zeros((blocks,), dtype=mx.float32)
        else:
            state["exp_avg"] = mx.zeros(parameter.shape, dtype=mx.float32)

    def apply_single(self, gradient: mx.array, parameter: mx.array, state: dict):
        if self._use_fused_bf16_sr(parameter) and "exp_avg_q" in state:
            sr_step = state.get("sr_step", mx.zeros((1,), dtype=mx.uint32)) + mx.array([1], dtype=mx.uint32)
            next_param, next_q, next_scale = _fused_clion_bf16_sr(
                parameter,
                gradient,
                state["exp_avg_q"],
                state["exp_avg_scale"],
                self.learning_rate,
                sr_step,
                beta1=self.beta1,
                beta2=self.beta2,
                sparse_momentum=self.sparse_momentum,
            )
            state["sr_step"] = sr_step
            state["exp_avg_q"] = next_q
            state["exp_avg_scale"] = next_scale
            state.pop("master_parameter", None)
            state.pop("exp_avg", None)
            return next_param
        gradient = gradient.astype(mx.float32)
        use_eight_bit = self.eight_bit and parameter.size >= QUANT_BLOCK_SIZE
        if "exp_avg_q" in state:
            momentum = dequantize_blockwise(
                state["exp_avg_q"],
                state["exp_avg_scale"],
                gradient.shape,
            )
        elif "exp_avg" in state:
            momentum = state["exp_avg"]
        else:
            momentum = mx.zeros(parameter.shape, dtype=mx.float32)
        update = mx.sign(self.beta1 * momentum + (1.0 - self.beta1) * gradient)
        update = cautious_mask(update, gradient)
        if self.sparse_momentum:
            momentum = mx.where(gradient != 0, self.beta2 * momentum + (1.0 - self.beta2) * gradient, momentum)
        else:
            momentum = self.beta2 * momentum + (1.0 - self.beta2) * gradient
        if use_eight_bit:
            state["exp_avg_q"], state["exp_avg_scale"] = quantize_blockwise(momentum)
            state.pop("exp_avg", None)
        else:
            state["exp_avg"] = momentum
            state.pop("exp_avg_q", None)
            state.pop("exp_avg_scale", None)
        master_parameter = state.get("master_parameter", parameter.astype(mx.float32))
        master_parameter = (
            master_parameter - self.learning_rate.astype(mx.float32) * update
        ).astype(mx.float32)
        state["master_parameter"] = master_parameter
        return master_parameter.astype(parameter.dtype)


class CMUD(optim.MultiOptimizer):
    """MUD on the body, cautious Lion on the embeddings and everything else.

    Three groups, not two: modded-nanogpt's largest win after Muon was untying
    the output head from the input embedding and running the embedding at a much
    higher rate than the body. Both of those tables are lookup-shaped rather than
    matrix-shaped, so neither belongs in MUD's whitening; giving them their own
    optimizer is what makes a separate rate expressible.

    ``clion_interval`` (NanoGPT-speedrun R39): apply both C-Lion groups only every
    N optimizer steps; MUD still runs every step. ``1`` = every step (legacy);
    ``2`` = every other step. Off-step embedding/head/norm grads are dropped (not
    accumulated) so momentum state for those groups only advances on C-Lion steps.
    """

    def __init__(
        self,
        *,
        mud_learning_rate: float,
        fallback_learning_rate: float,
        weight_decay: float,
        momentum: float = 0.95,
        passes: int = 1,
        betas: tuple[float, float] = (0.95, 0.98),
        eight_bit: bool = True,
        mud_eight_bit: bool = False,
        block_size: int | None = None,
        mud_master_dtype: str = "float16",
        clion_master_dtype: str = "float32",
        clion_sparse_embeddings: bool = False,
        embedding_learning_rate: float | None = None,
        cautious_weight_decay: bool = True,
        clion_interval: int = 1,
        mud_momentum_start: float | None = None,
        mud_max_row_rms: float | None = None,
    ):
        self.mud_learning_rate = mud_learning_rate
        self.fallback_learning_rate = fallback_learning_rate
        # None keeps embeddings on the fallback rate, i.e. the pre-split behaviour.
        self.embedding_learning_rate = (
            fallback_learning_rate if embedding_learning_rate is None else embedding_learning_rate
        )
        if int(clion_interval) < 1:
            raise ValueError("clion_interval must be >= 1")
        self.clion_interval = int(clion_interval)
        # NanoGPT-speedrun R9: warm momentum from start → peak over LR warmup.
        # None or equal to peak disables the ramp.
        self.mud_momentum = float(momentum)
        self.mud_momentum_start = (
            float(momentum) if mud_momentum_start is None else float(mud_momentum_start)
        )
        self.mud_max_row_rms = mud_max_row_rms
        mud = MUD(
            mud_learning_rate,
            momentum,
            passes,
            weight_decay,
            block_size,
            mud_eight_bit,
            mud_master_dtype,
            cautious_weight_decay,
            max_row_rms=mud_max_row_rms,
        )
        embedding = CLion(
            self.embedding_learning_rate,
            betas,
            eight_bit,
            master_dtype=clion_master_dtype,
            sparse_momentum=clion_sparse_embeddings,
        )
        clion = CLion(
            fallback_learning_rate,
            betas,
            eight_bit,
            # Keep tiny fallback params (router q/k, residual_proj, norms, drafter; <4 MB)
            # in exact FP32 master precision while Engram/embedding tables use clion_master_dtype.
            master_dtype="float32",
            sparse_momentum=False,
        )
        super().__init__(
            [mud, embedding, clion],
            [self._is_mud_parameter, self._is_embedding_parameter],
        )

    def _split_dictionary(self, gradients: dict):
        # tree_unflatten turns an empty group into [], and Optimizer.init then
        # indexes into it and raises. Any model without an embedding-shaped
        # parameter -- a bare nn.Linear in a test, say -- hits that.
        return [part if part else {} for part in super()._split_dictionary(gradients)]

    def apply_gradients(self, gradients: dict, parameters: dict):
        # mlx tree_merge raises when both groups hold {} at one list slot, which
        # DiffusionBlocks' idle-block gradients (``blocks[i] = {}``) produce.
        # Leaves are disjoint across groups, so a flat merge is exact.
        flat = []
        for optimizer, part in zip(self.optimizers, self._split_dictionary(gradients)):
            flat.extend(tree_flatten(optimizer.apply_gradients(part, parameters)))
        return tree_unflatten(flat)

    @staticmethod
    def _is_embedding_parameter(path: str, parameter: mx.array) -> bool:
        """Token-indexed tables: the input embedding and an untied output head."""
        return (
            path.endswith("embedding.weight")
            or path.endswith("loop_embed.weight")
            or path.endswith("lm_head.weight")
        )

    @classmethod
    def _is_mud_parameter(cls, path: str, parameter: mx.array) -> bool:
        depthwise_conv = path.endswith("short_conv_weight") or path.endswith("path_conv_weight")
        depth_query = path.endswith("attn_res_mix.proj.weight") or path.endswith("mlp_res_mix.proj.weight")
        if path.endswith(".bias"):
            return False
        is_stacked_rfmoe = parameter.ndim == 3 and (
            path.endswith(
                (
                    ".moe.bank.a_gate",
                    ".moe.bank.b_gate",
                    ".moe.bank.w_up",
                    ".moe.bank.w_mid",
                    ".moe.bank.w_down",
                )
            )
        )
        return (
            (parameter.ndim == 2 or is_stacked_rfmoe)
            and not cls._is_embedding_parameter(path, parameter)
            and not depthwise_conv
            and not depth_query
        )

    def should_update_clion(self, optimizer_step_index: int) -> bool:
        """True when C-Lion groups should run on this 0-based optimizer step."""
        return (int(optimizer_step_index) % self.clion_interval) == 0

    def update_mud_only(self, model, gradients: dict) -> None:
        """Apply MUD to matrix weights only; leave embedding/fallback C-Lion frozen."""
        parts = self._split_dictionary(gradients)
        mud_updates = self.optimizers[0].apply_gradients(parts[0], model)
        model.update(mud_updates)

    def set_lr_multiplier(self, multiplier: float | mx.array) -> None:
        self.optimizers[0].learning_rate = self.mud_learning_rate * multiplier
        self.optimizers[1].learning_rate = self.embedding_learning_rate * multiplier
        self.optimizers[2].learning_rate = self.fallback_learning_rate * multiplier

    def set_mud_momentum(self, momentum: float | mx.array) -> None:
        """Set live MUD heavy-ball coefficient (warmup-safe under mx.compile)."""
        self.optimizers[0].momentum = momentum

    def momentum_at(self, step: int, warmup_steps: int) -> float:
        """Linear ramp start→peak over ``warmup_steps``, then hold peak (R9)."""
        return momentum_warmup(
            step,
            warmup_steps,
            start=self.mud_momentum_start,
            peak=self.mud_momentum,
        )

    def checkpoint_config(self) -> dict:
        mud, embedding, clion = self.optimizers
        return {
            "mud_learning_rate": self.mud_learning_rate,
            "fallback_learning_rate": self.fallback_learning_rate,
            "embedding_learning_rate": self.embedding_learning_rate,
            "weight_decay": mud.weight_decay,
            "momentum": self.mud_momentum,
            "mud_momentum_start": self.mud_momentum_start,
            "passes": mud.passes,
            "block_size": mud.block_size,
            "betas": [clion.beta1, clion.beta2],
            "eight_bit": clion.eight_bit,
            "mud_eight_bit": mud.eight_bit,
            "mud_master_dtype": mud.master_dtype,
            "clion_master_dtype": embedding.master_dtype,
            "clion_sparse_embeddings": embedding.sparse_momentum,
            "cautious_weight_decay": mud.cautious_weight_decay,
            "clion_interval": self.clion_interval,
        }
