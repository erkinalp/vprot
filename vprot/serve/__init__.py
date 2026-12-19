"""vProt v0.2 resident multi-model GPU serving engine."""
from __future__ import annotations

from vprot.serve.batcher import (
    DEFAULT_L_BUCKETS,
    LengthBucketedBatcher,
    assign_length_bucket,
    estimate_pdb_length,
    estimate_sequences_length,
)
from vprot.serve.server import ServeConfig, VProtServer
from vprot.serve.vram_manager import (
    DEFAULT_MODEL_SPECS,
    ModelPool,
    ModelSlot,
    ModelSpec,
    VramBudgetError,
    resolve_model_name,
)
from vprot.serve.workers import (
    Af2Worker,
    Boltz2Worker,
    JsonStdioWorker,
    WorkerError,
    build_default_worker_factory,
)

__all__ = [
    "Af2Worker",
    "Boltz2Worker",
    "DEFAULT_L_BUCKETS",
    "DEFAULT_MODEL_SPECS",
    "JsonStdioWorker",
    "LengthBucketedBatcher",
    "ModelPool",
    "ModelSlot",
    "ModelSpec",
    "ServeConfig",
    "VProtServer",
    "VramBudgetError",
    "WorkerError",
    "assign_length_bucket",
    "build_default_worker_factory",
    "estimate_pdb_length",
    "estimate_sequences_length",
    "resolve_model_name",
]
