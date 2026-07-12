"""Versioned dataset writing: CSV + optional HDF5 + SHA-256 manifest.

Every atlas/UQ run writes its outputs through ``save_dataset`` so the
published data/ directory carries a manifest.json with file hashes,
package version, and dependency versions -- the reproducibility contract
promised in the paper's data-availability statement.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["save_dataset", "sha256_of", "write_manifest"]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _versions() -> dict:
    import matplotlib
    import scipy

    from . import __version__
    return {
        "nozzlemoc": __version__,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
        "platform": platform.platform(),
    }


def write_manifest(outdir: Path, extra: dict | None = None) -> Path:
    """Hash every data file in ``outdir`` into manifest.json."""
    outdir = Path(outdir)
    files = sorted(p for p in outdir.rglob("*")
                   if p.is_file() and p.name != "manifest.json")
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "versions": _versions(),
        "files": {str(p.relative_to(outdir)).replace("\\", "/"): {
            "sha256": sha256_of(p), "bytes": p.stat().st_size} for p in files},
    }
    if extra:
        manifest["run_config"] = extra
    path = outdir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2))
    return path


def save_dataset(df: pd.DataFrame, name: str, outdir="data",
                 config: dict | None = None, hdf5: bool = True) -> dict:
    """Write a DataFrame as CSV (+HDF5 if h5py present) and refresh manifest."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / f"{name}.csv"
    df.to_csv(csv_path, index=False)
    written = {"csv": str(csv_path)}
    if hdf5:
        try:
            import h5py
            h5_path = outdir / f"{name}.h5"
            with h5py.File(h5_path, "w") as f:
                for col in df.columns:
                    data = df[col].to_numpy()
                    if data.dtype == object:
                        data = data.astype("S")
                    f.create_dataset(col, data=data)
            written["h5"] = str(h5_path)
        except ImportError:
            pass
    write_manifest(outdir, extra=config)
    written["manifest"] = str(outdir / "manifest.json")
    return written
