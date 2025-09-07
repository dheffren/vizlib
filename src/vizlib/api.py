from __future__ import annotations
from pathlib import Path
import numpy as np
from .store import ParquetStore
from .slice import compile_slice
from .query import query_embeddings, query_metrics_on_slice, query_details

class VizLib:
    def __init__(self, run_dir: str | Path):
        self.root = Path(run_dir)
        self.store = ParquetStore(self.root)

    # --- logging ---
    def log_metrics(self, step: int, **kv: float) -> None:
        self.store.append_metrics(step, kv)

    def log_samples(self, step: int, ids, **cols) -> None:
        """ids: array-like; cols: loss, label, pred, margin, split, etc."""
        self.store.append_samples(step, ids, cols)

    def log_embedding2d(self, step: int, ids, x, y, tag: str = "latent") -> None:
        self.store.append_embeddings2d(step, ids, x, y, tag)

    # --- queries ---
    def slice(self, expr: str):
        """Compile textual predicate to Polars expression."""
        return compile_slice(expr, schema=self.store.schema_columns())

    def embeddings(self, tag: str, slice_expr):
        return query_embeddings(self.store, tag, slice_expr)

    def metrics(self, slice_expr):
        return query_metrics_on_slice(self.store, slice_expr)

    def details(self, sample_id: str):
        return query_details(self.store, sample_id)