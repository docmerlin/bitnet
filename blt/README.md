# BLT (MLX)

Separate Byte Latent Transformer stack for ternary BLT training and cached-teacher distillation on Apple Silicon / Metal (MLX).

Main entrypoint:

- `python3 -m blt ...` (delegates to `blt.mlx_train`)

Notes:

- Activations stay full precision. Absmax fake-quant / `activation_bits` were removed;
  native fp8-e4m3 is MLX BitNet only (`mlx_model.MLXHBitLinear`), not this stack.
- MLX projections preserve the model's floating dtype, including BF16 after
  `model.set_dtype(mx.bfloat16)`. CE/KL/MTP losses accumulate in FP32.
- `python -m blt.mlx_train --mud-eight-bit --mud-master-dtype bfloat16` opts into
  compact MUD momentum/master state. Defaults retain FP32 MUD state; compact
  state passes learning smoke tests but has no long-run quality validation.
  Saved MLX model exports include `training_config.json` describing these settings;
  they do not include optimizer state for resuming training.
- `blt/teacher_cache.py` stores precomputed top-k teacher logits and patch boundaries
  on disk in NumPy format so MLX training runs with zero PyTorch dependency.
- `TrainingConfig.patches_per_sequence` uses **positional uniform** boundaries,
  not whole-sequence entropy ranking. For a fixed sequence length/count, changing
  future content cannot move earlier boundaries. This mode skips entropy inference
  and ignores `max_patch_length` to preserve the exact, unpadded patch count.
- Without a fixed count, `MLXByteEntropyModel` uses causal next-byte thresholding
  plus `max_patch_length`. Generation (`blt/mlx_generate.py`) uses those same rules,
  including cap-forced boundaries, regardless of speculation window.
