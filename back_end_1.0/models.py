
from __future__ import annotations
from typing import Optional, Dict, Any
import numpy as np
import pandas as pd
import joblib
import os

# Optional torch and xgboost imports guarded
try:
    import torch
    import torch.nn as nn
except Exception:
    torch = None
    nn = None

try:
    from xgboost.sklearn import XGBClassifier
except Exception:
    XGBClassifier = None

from .preprocess import FeatureAligner

def load_sklearn_model(model_path: str):
    return joblib.load(model_path)

def predict_sklearn(model, X_df: pd.DataFrame) -> np.ndarray:
    # Prefer predict_proba if available (binary: take positive class)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_df)  # shape (n, 2) usually
        if proba.ndim == 2 and proba.shape[1] > 1:
            return proba[:, 1]
        return proba.ravel()
    else:
        # Fallback to decision_function or predict
        if hasattr(model, "decision_function"):
            score = model.decision_function(X_df)
            if isinstance(score, np.ndarray):
                return score.ravel()
            return np.asarray(score)
        pred = model.predict(X_df)
        return pred.astype(float)

def load_torch_model(model_path: str, input_dim: int, model_builder):
    if torch is None:
        raise RuntimeError("PyTorch is not available in this environment.")
    model = model_builder(input_dim)
    state = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model

def predict_torch(model, X_df: pd.DataFrame, batch_size: int = 1024) -> np.ndarray:
    if torch is None:
        raise RuntimeError("PyTorch is not available in this environment.")
    with torch.no_grad():
        X = torch.tensor(X_df.values, dtype=torch.float32)
        out = model(X).squeeze(1).numpy()
    return out

def align_features(X_df: pd.DataFrame, aligner_path: Optional[str]) -> pd.DataFrame:
    if aligner_path and os.path.exists(aligner_path):
        fa = FeatureAligner.load(aligner_path)
        return fa.transform(X_df)
    return X_df
