"""Compatibility re-export of `vprot.serve` and `VProtClient` under `cudesign.serve`."""
from __future__ import annotations

from vprot.client import VProtClient, VProtClientError
from vprot.serve import (
    LengthBucketedBatcher,
    ModelPool,
    ServeConfig,
    VProtServer,
    VramBudgetError,
    assign_length_bucket,
)

CuDesignClient = VProtClient

__all__ = [
    "CuDesignClient",
    "LengthBucketedBatcher",
    "ModelPool",
    "ServeConfig",
    "VProtClient",
    "VProtClientError",
    "VProtServer",
    "VramBudgetError",
    "assign_length_bucket",
]
