
from __future__ import annotations
import io
import os
import zipfile
from typing import List, Tuple, Optional, Union
import numpy as np
import pandas as pd

def read_csv_bytes(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Read a single CSV file from raw bytes."""
    bio = io.BytesIO(file_bytes)
    df = pd.read_csv(bio)
    return df

def read_csv_folder_from_zip(zip_bytes: bytes, inner_ext: str = ".csv") -> pd.DataFrame:
    """Combine all CSVs from a ZIP archive into a single DataFrame (row-wise concat)."""
    zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    frames = []
    for name in zf.namelist():
        if name.lower().endswith(inner_ext):
            with zf.open(name) as fh:
                frames.append(pd.read_csv(fh, index_col=0))
    if not frames:
        raise ValueError("No CSV files found in the uploaded ZIP.")
    df = pd.concat(frames, axis=0)
    df = df.sort_index()
    return df

def drop_index_artifacts(df: pd.DataFrame) -> pd.DataFrame:
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
    return df

def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning similar to training scripts:
    - replace +/-inf with NaN then drop or fill depending on use-case
      (here: fill with 0 to be conservative for inference)
    - fill NaN with 0
    - keep column order as-is
    """
    df = df.copy()
    df = df.replace([np.inf, -np.inf], np.nan)
    # don't drop rows at inference; fill instead to avoid losing requests
    df = df.fillna(0)
    return df

def drop_constant_and_allnan(df: pd.DataFrame) -> pd.DataFrame:
    nunique = df.nunique(dropna=True)
    same_value_cols = [c for c in df.columns if nunique.get(c, 2) == 1]
    nan_cols = df.columns[df.isna().all()].tolist()
    columns_to_drop = sorted(set(same_value_cols + nan_cols))
    if columns_to_drop:
        df = df.drop(columns=columns_to_drop)
    return df
