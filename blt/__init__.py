"""Byte Latent Transformer (BLT) MLX package.

Import from submodules directly to avoid name shadowing::

    from blt.mlx_generate import generate
    from blt.mlx_model import MLXTernaryBLTModel
    from blt.mlx_train import MLXBLTTrainer
"""

from blt.config import TernaryBLTConfig

__all__ = [
    "TernaryBLTConfig",
]
