import polars as pl
from .store import ParquetStore

def _scan(store: ParquetStore, name: str) -> pl.LazyFrame: #scan for a given string. 
    return pl.scan_parquet(store._tbl_path(name))

def query_embeddings(store: ParquetStore, tag: str, slice_expr: pl.Expr) -> pl.DataFrame:
    emb = _scan(store, "embeddings").filter(pl.col("tag")==tag)
    samp = _scan(store, "samples").select(["run","step","sample_id","label","loss"])
    return emb.filter(slice_expr).join(samp, on=["run","step","sample_id"], how="left").collect()

def query_metrics_on_slice(store: ParquetStore, slice_expr: pl.Expr) -> pl.DataFrame:
    samp = _scan(store, "samples").filter(slice_expr)
    return samp.groupby("step").agg(pl.mean("loss").alias("loss_mean"),
                                    pl.count().alias("n")).collect()

def query_details(store: ParquetStore, sample_id: str) -> pl.DataFrame:
    samp = _scan(store, "samples").filter(pl.col("sample_id")==sample_id)
    emb  = _scan(store, "embeddings").filter(pl.col("sample_id")==sample_id)
    return samp.join(emb, on=["run","step","sample_id"], how="left").collect().sort("step")
