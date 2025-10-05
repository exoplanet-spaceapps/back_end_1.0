from __future__ import annotations
import os
from typing import Optional
from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import joblib
from flask_cors import CORS

from .io_utils import read_csv_bytes, read_csv_folder_from_zip, drop_index_artifacts, basic_clean, drop_constant_and_allnan
from .preprocess import split_label, FeatureAligner
from .models import load_sklearn_model, predict_sklearn, load_torch_model, predict_torch

# If your NN architecture is defined elsewhere, you can import it.
# For demo, we'll rebuild the small model used in training (same dimensions required).
try:
    import torch
    import torch.nn as nn
except Exception:
    torch = None
    nn = None

class ExoplanetModel(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.layer1 = nn.Sequential(nn.Linear(input_dim, 256), nn.BatchNorm1d(256), nn.GELU())
        self.layer2 = nn.Sequential(nn.Linear(256, 64), nn.BatchNorm1d(64), nn.GELU())
        self.output = nn.Sequential(nn.Linear(64, 1), nn.Sigmoid())
    def forward(self, x):
        x = self.layer1(x); x = self.layer2(x); return self.output(x)

def create_app():
    app = Flask(__name__)

    def _prepare_df(file_storage, is_zip: bool = False) -> pd.DataFrame:
        raw = file_storage.read()
        if is_zip:
            df = read_csv_folder_from_zip(raw)
        else:
            df = read_csv_bytes(raw, file_storage.filename)
        df = drop_index_artifacts(df)
        df = basic_clean(df)
        return df

    def _maybe_align(df: pd.DataFrame, aligner_path: Optional[str]) -> pd.DataFrame:
        if aligner_path and os.path.exists(aligner_path):
            fa = FeatureAligner.load(aligner_path)
            df = fa.transform(df)
        return df

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({"ok": True})


    @app.route("/predict/rf", methods=["POST"])  # expects: file (csv), model_path, optional label_col, optional aligner_path
    def predict_rf():
        if 'file' not in request.files:
            return jsonify({"error": "file is required"}), 400
        model_path = request.form.get("model_path", "")
        label_col = request.form.get("label_col", None)
        aligner_path = request.form.get("aligner_path", None)
        if not model_path or not os.path.exists(model_path):
            return jsonify({"error": "model_path missing or not found"}), 400

        df = _prepare_df(request.files['file'], is_zip=False)
        X, _ = split_label(df, label_col)
        X = _maybe_align(X, aligner_path)
        model = load_sklearn_model(model_path)
        scores = predict_sklearn(model, X)
        preds = (scores >= 0.5).astype(int).tolist()
        return jsonify({"pred_proba": scores.tolist(), "pred_label": preds})

    @app.route("/predict/xgb", methods=["POST"])  # supports a ZIP of many CSVs or a single CSV
    def predict_xgb():
        if 'file' not in request.files:
            return jsonify({"error": "file is required"}), 400
        model_path = request.form.get("model_path", "")
        label_col = request.form.get("label_col", None)
        aligner_path = request.form.get("aligner_path", None)
        is_zip = request.form.get("is_zip", "false").lower() == "true"
        if not model_path or not os.path.exists(model_path):
            return jsonify({"error": "model_path missing or not found"}), 400

        df = _prepare_df(request.files['file'], is_zip=is_zip)
        X, _ = split_label(df, label_col)
        X = _maybe_align(X, aligner_path)
        model = load_sklearn_model(model_path)
        scores = predict_sklearn(model, X)
        preds = (scores >= 0.5).astype(int).tolist()
        return jsonify({"pred_proba": scores.tolist(), "pred_label": preds})

    @app.route("/predict/nn", methods=["POST"])  # expects: file (csv), model_path (.pt), optional aligner_path
    def predict_nn():
        if 'file' not in request.files:
            return jsonify({"error": "file is required"}), 400
        model_path = request.form.get("model_path", "")
        label_col = request.form.get("label_col", None)
        aligner_path = request.form.get("aligner_path", None)
        threshold = float(request.form.get("threshold", 0.5))
        if not model_path or not os.path.exists(model_path):
            return jsonify({"error": "model_path missing or not found"}), 400

        df = _prepare_df(request.files['file'], is_zip=False)
        X, _ = split_label(df, label_col)
        X = _maybe_align(X, aligner_path)

        # Build the same architecture; require the aligned columns to define input_dim
        input_dim = X.shape[1]
        if nn is None:
            return jsonify({"error": "PyTorch not available in this environment."}), 500
        model = ExoplanetModel(input_dim)
        import torch
        state = torch.load(model_path, map_location="cpu")
        model.load_state_dict(state)
        model.eval()

        with torch.no_grad():
            logits = model(torch.tensor(X.values, dtype=torch.float32)).squeeze(1).numpy()
        preds = (logits >= threshold).astype(int).tolist()
        return jsonify({"pred_proba": logits.tolist(), "pred_label": preds})
    
    @app.route("/predict", methods=["POST"])
    def get_prediction():
        """Run predictions using all available models."""
        model_types = ["rf", "xgb", "nn"]
        results = {}
        errors = []

        for model_type in model_types:
            try:
                if model_type == "rf":
                    response = predict_rf()
                    # Extract JSON data from Response object
                    if hasattr(response, 'get_json'):
                        results["rf"] = response.get_json()
                    else:
                        results["rf"] = response[0].get_json() if isinstance(response, tuple) else response
                elif model_type == "xgb":
                    response = predict_xgb()
                    if hasattr(response, 'get_json'):
                        results["xgb"] = response.get_json()
                    else:
                        results["xgb"] = response[0].get_json() if isinstance(response, tuple) else response
                elif model_type == "nn":
                    response = predict_nn()
                    if hasattr(response, 'get_json'):
                        results["nn"] = response.get_json()
                    else:
                        results["nn"] = response[0].get_json() if isinstance(response, tuple) else response
            except Exception as e:
                errors.append({model_type: str(e)})
                results[model_type] = {"error": f"Failed to run {model_type} model: {str(e)}"}

        if errors:
            return jsonify({"results": results, "errors": errors}), 207  # Multi-Status
        return jsonify(results)


    CORS(app)
    return app
