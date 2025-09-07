
import pyarrow as pa, pyarrow.parquet as pq
"""
How to extend these tables? 
A. Namespaced extra columns (allow arb extra columns but rec prefix")
B. use "extras" struct column 

We especify column types to allow faster queries and smaller storage use. 
"""
samples_schema = pa.schema([
  ("run", pa.string()),
  ("step", pa.int32()),
  ("sample_id", pa.string()),
  ("split", pa.string()),
  ("label", pa.int16()),
  ("pred", pa.int16()),
  ("loss", pa.float32()),
  ("margin", pa.float32()),
  ("prob_true", pa.float32()),
  # one struct for extras — starts empty; all fields nullable
  ("extras", pa.struct([])),
])

emb_schema = pa.schema([
  ("run", pa.string()),
  ("step", pa.int32()),
  ("sample_id", pa.string()),
  ("tag", pa.string()),
  ("x", pa.float32()), ("y", pa.float32()),
  ("pca16", pa.list_(pa.float16(), list_size=16)),
  ("extras", pa.struct([])),  # e.g., layer, head, norm
])
metrics_schema = pa.schema([
    ("run", pa.string()),
    ("step", pa.int32()),
    ("name", pa.string()),
    ("value", pa.float32()),
])