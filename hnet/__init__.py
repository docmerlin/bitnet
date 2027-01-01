"""Ternary H-Net (Dynamic Chunking) package for end-to-end byte-level modeling.

Implements:
  "Dynamic Chunking for End-to-End Hierarchical Sequence Modeling"
  (Sukjun Hwang, Brandon Wang, Albert Gu — arXiv:2507.07955, ICLR 2026).
"""

from hnet.config import TernaryHNetConfig

__all__ = [
    "TernaryHNetConfig",
    "bitloom_config",
    "bitloom_engram_config",
    "bitloom_stage_dims",
    "build_bitloom",
]


def __getattr__(name: str):
    if name in ("bitloom_config", "bitloom_engram_config", "bitloom_stage_dims", "build_bitloom"):
        from hnet import mlx_main

        return getattr(mlx_main, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
