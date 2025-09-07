
import sys
print(sys.path)
import os

from vizlib.api import VizLib
import numpy as np, polars as pl
from pathlib import Path
def test_roundtrip(tmp_path: Path):
    dlx = VizLib(tmp_path / "exp1")
    ids = np.arange(5)
    dlx.log_samples(1, ids, split="val", label=np.array([0,1,0,1,0]),
                    pred=np.array([0,1,1,1,0]), loss=np.array([.1,.2,.9,.3,.4]),
                    margin=np.array([.5,.5,-.1,.2,.1]))
    dlx.log_embedding2d(1, ids, x=[0,1,2,3,4], y=[0,1,0,1,0], tag="latent")
    expr = dlx.slice('split=="val" & loss>0.3')
    pts = dlx.embeddings("latent", expr)
    assert isinstance(pts, pl.DataFrame)
    assert pts.height == 3
path = Path.cwd()
test_roundtrip(path)