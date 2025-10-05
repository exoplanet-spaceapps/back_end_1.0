from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Optional, List, Tuple, Dict
import numpy as np
import pandas as pd
import joblib

@dataclass
class FeatureAligner:
    """Ensure incoming DataFrame has the same columns (order + presence) used at training time.
    - unknown columns are dropped
    - missing columns are added with a fill value (default 0)
    """
    feature_names: List[str]
    fill_value: float = 0.0

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        # Drop unknown
        known = [c for c in self.feature_names if c in df.columns]
        missing = [c for c in self.feature_names if c not in df.columns]
        X_known = df[known].copy()
        # Add missing with fill_value
        for m in missing:
            X_known[m] = self.fill_value
        # Reorder
        X_known = X_known[self.feature_names]
        return X_known

    def save(self, path: str):
        joblib.dump(asdict(self), path)

    @staticmethod
    def load(path: str) -> "FeatureAligner":
        data = joblib.load(path)
        return FeatureAligner(**data)

def split_label(df: pd.DataFrame, label_col: Optional[str]) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    if label_col and label_col in df.columns:
        y = df[label_col]
        X = df.drop(columns=[label_col])
        return X, y
    return df.copy(), None
