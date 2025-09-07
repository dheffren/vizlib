# src/dlx/store.py
from __future__ import annotations
from pathlib import Path
import pyarrow as pa, pyarrow.parquet as pq
import numpy as np
from typing import Dict, Any

class ParquetStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        (self.root / "tables").mkdir(parents=True, exist_ok=True)

    def _tbl_path(self, name: str) -> Path:
        return self.root / "tables" / f"{name}.parquet"

    def append_metrics(self, step: int, kv: Dict[str, float]) -> None:
        rows = [{"run": self.root.name, "step": step, "name": k, "value": float(v)}
                for k, v in kv.items()]
        _append(self._tbl_path("metrics"), rows)

    def append_samples(self, step: int, ids, cols: Dict[str, Any]) -> None:
        n = len(ids)
        rows = []
        for i in range(n):
            row = {"run": self.root.name, "step": step, "sample_id": str(ids[i])}
            for k, v in cols.items():
                row[k] = (v[i] if hasattr(v, "__len__") and not isinstance(v, (str, bytes)) else v)
            rows.append(row)
        _append(self._tbl_path("samples"), rows)

    def append_embeddings2d(self, step: int, ids, x, y, tag: str) -> None:
        rows = [{"run": self.root.name, "step": step, "sample_id": str(ids[i]),
                 "tag": tag, "x": float(x[i]), "y": float(y[i])}
                for i in range(len(ids))]
        _append(self._tbl_path("embeddings"), rows)

    def schema_columns(self) -> list[str]:
        # Minimal set used by the slice compiler
        return ["run","step","sample_id","split","label","pred","loss","margin","x","y","tag"]

def _append(path: Path, rows: list[dict]) -> None:
    table = pa.Table.from_pylist(rows)
    # Use append row-groups instead of read-concat-write in real use; this is fine to start.
    if path.exists():
        old = pq.read_table(path)
        table = pa.concat_tables([old, table], promote=True)
    pq.write_table(table, path, compression="zstd", compression_level=5)