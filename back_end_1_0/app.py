"""
Exoplanet Prediction Backend Service.

A Flask-based API for serving machine learning models to predict exoplanet characteristics.
Supports multiple model types including Random Forest, XGBoost, and Neural Networks.
"""

from __future__ import annotations
import os
import time
from typing import Optional, Dict, Any, Tuple
from pathlib import Path
from functools import wraps
from datetime import datetime
import traceback

from flask import Flask, request, jsonify, Response
from flask_cors import CORS
from werkzeug.exceptions import RequestEntityTooLarge
import pandas as pd
import numpy as np

# Local imports
from .io_utils import (
    read_csv_bytes,
    read_csv_folder_from_zip,
    drop_index_artifacts,
    basic_clean,
    validate_dataframe,
    DataReadError
)
from .preprocess import split_label, FeatureAligner
from .models import (
    SklearnModel,
    TorchModel,
    ModelEnsemble,
    load_sklearn_model,
    predict_sklearn,
    predict_torch,
    align_features,
    ModelLoadError,
    PredictionError,
    TORCH_AVAILABLE,
    SKLEARN_AVAILABLE
)
from .config import get_config, Config
from .logger import setup_logger, log_request_info, log_response_info, log_error

# PyTorch imports (optional)
if TORCH_AVAILABLE:
    import torch
    import torch.nn as nn
else:
    torch = None
    nn = None

# Initialize logger
logger = setup_logger("exoplanet_backend")


class ExoplanetModel(nn.Module if nn else object):
    """
    Neural network model for exoplanet classification.

    Architecture:
        - Input layer: Variable dimension based on features
        - Hidden layer 1: 256 units with BatchNorm and GELU activation
        - Hidden layer 2: 64 units with BatchNorm and GELU activation
        - Output layer: 1 unit with Sigmoid activation
    """

    def __init__(self, input_dim: int):
        """Initialize the model with given input dimension."""
        if not nn:
            raise ImportError("PyTorch is not available")
        super().__init__()
        self.layer1 = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.GELU()
        )
        self.layer2 = nn.Sequential(
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.GELU()
        )
        self.output = nn.Sequential(
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network."""
        x = self.layer1(x)
        x = self.layer2(x)
        return self.output(x)


def create_app(config: Optional[Config] = None) -> Flask:
    """
    Create and configure the Flask application.

    Args:
        config: Optional configuration object

    Returns:
        Configured Flask application
    """
    app = Flask(__name__)

    # Load configuration
    if config is None:
        config = get_config()

    # Configure Flask app
    app.config['MAX_CONTENT_LENGTH'] = config.api.max_file_size
    app.config['JSON_SORT_KEYS'] = False

    # Setup CORS if enabled
    if config.api.enable_cors:
        CORS(app, origins=config.api.cors_origins)

    # Request timing middleware
    @app.before_request
    def before_request():
        """Log incoming requests and start timing."""
        request.start_time = time.time()
        log_request_info(logger, request)

    @app.after_request
    def after_request(response: Response) -> Response:
        """Log response and timing information."""
        if hasattr(request, 'start_time'):
            duration = time.time() - request.start_time
            log_response_info(logger, response, duration)
            response.headers['X-Request-Duration'] = f"{duration:.3f}s"
        return response

    # Error handlers
    @app.errorhandler(RequestEntityTooLarge)
    def handle_large_file(e):
        """Handle file size limit exceeded."""
        logger.warning(f"File too large: {e}")
        return jsonify({
            "error": "File too large",
            "max_size_mb": config.api.max_file_size / (1024 * 1024)
        }), 413

    @app.errorhandler(Exception)
    def handle_error(e):
        """Handle unexpected errors."""
        log_error(logger, e, "request processing")
        if app.debug:
            return jsonify({
                "error": str(e),
                "type": e.__class__.__name__,
                "traceback": traceback.format_exc()
            }), 500
        return jsonify({"error": "Internal server error"}), 500

    # Helper functions
    def require_file(f):
        """Decorator to require file upload."""
        @wraps(f)
        def decorated_function(*args, **kwargs):
            if 'file' not in request.files:
                return jsonify({"error": "No file provided"}), 400
            file = request.files['file']
            if file.filename == '':
                return jsonify({"error": "No file selected"}), 400

            # Check file extension
            ext = Path(file.filename).suffix.lower()
            if ext not in config.api.allowed_extensions:
                return jsonify({
                    "error": f"Invalid file type: {ext}",
                    "allowed": config.api.allowed_extensions
                }), 400

            return f(*args, **kwargs)
        return decorated_function

    def _prepare_df(file_storage, is_zip: bool = False) -> pd.DataFrame:
        """
        Prepare DataFrame from uploaded file.

        Args:
            file_storage: Flask file storage object
            is_zip: Whether the file is a ZIP archive

        Returns:
            Prepared DataFrame

        Raises:
            DataReadError: If file cannot be read
        """
        try:
            raw = file_storage.read()

            if is_zip:
                df = read_csv_folder_from_zip(raw)
            else:
                df = read_csv_bytes(raw, file_storage.filename)

            df = drop_index_artifacts(df)
            df = basic_clean(df)

            # Apply data constraints from config
            if config.data.max_rows and len(df) > config.data.max_rows:
                logger.warning(f"Truncating DataFrame from {len(df)} to {config.data.max_rows} rows")
                df = df.head(config.data.max_rows)

            validate_dataframe(df)
            return df

        except Exception as e:
            log_error(logger, e, "data preparation")
            raise DataReadError(f"Failed to prepare data: {str(e)}")

    def _maybe_align(df: pd.DataFrame, aligner_path: Optional[str]) -> pd.DataFrame:
        """Apply feature alignment if aligner path is provided."""
        if aligner_path and Path(aligner_path).exists():
            try:
                fa = FeatureAligner.load(aligner_path)
                df = fa.transform(df)
                logger.info(f"Applied feature alignment: {df.shape}")
            except Exception as e:
                log_error(logger, e, "feature alignment")
                raise
        return df

    # API Endpoints

    @app.route("/health", methods=["GET"])
    def health():
        """Health check endpoint."""
        return jsonify({
            "status": "healthy",
            "timestamp": datetime.utcnow().isoformat(),
            "version": "1.0.0",
            "models_available": {
                "sklearn": SKLEARN_AVAILABLE,
                "torch": TORCH_AVAILABLE
            }
        })

    @app.route("/info", methods=["GET"])
    def info():
        """Get service information and capabilities."""
        return jsonify({
            "service": "Exoplanet Prediction Backend",
            "version": "1.0.0",
            "endpoints": {
                "/health": "Health check",
                "/info": "Service information",
                "/predict/rf": "Random Forest predictions",
                "/predict/xgb": "XGBoost predictions",
                "/predict/nn": "Neural Network predictions",
                "/predict/ensemble": "Ensemble predictions",
                "/predict": "All model predictions",
                "/batch": "Batch predictions",
                "/validate": "Data validation"
            },
            "config": {
                "max_file_size_mb": config.api.max_file_size / (1024 * 1024),
                "allowed_extensions": config.api.allowed_extensions,
                "models_enabled": list(config.models.keys())
            }
        })

    @app.route("/validate", methods=["POST"])
    @require_file
    def validate_data():
        """Validate uploaded data without making predictions."""
        try:
            is_zip = request.form.get("is_zip", "false").lower() == "true"
            df = _prepare_df(request.files['file'], is_zip=is_zip)

            # Get statistics
            stats = {
                "rows": len(df),
                "columns": len(df.columns),
                "missing_values": df.isna().sum().to_dict(),
                "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
                "numeric_columns": df.select_dtypes(include=[np.number]).columns.tolist(),
                "memory_usage_mb": df.memory_usage(deep=True).sum() / (1024 * 1024)
            }

            return jsonify({
                "valid": True,
                "statistics": stats,
                "warnings": []
            })

        except Exception as e:
            return jsonify({
                "valid": False,
                "error": str(e),
                "type": e.__class__.__name__
            }), 400

    @app.route("/predict/rf", methods=["POST"])
    @require_file
    def predict_rf():
        """Random Forest model predictions."""
        try:
            # Check if model is enabled
            if not config.models.get("rf", {}).get("enabled", True):
                return jsonify({"error": "Random Forest model is disabled"}), 503

            # Get parameters
            model_path = request.form.get("model_path") or config.models["rf"].path
            label_col = request.form.get("label_col")
            aligner_path = request.form.get("aligner_path") or config.models["rf"].aligner_path
            threshold = float(request.form.get("threshold", config.models["rf"].threshold))

            if not model_path or not Path(model_path).exists():
                return jsonify({"error": f"Model not found: {model_path}"}), 404

            # Prepare data
            df = _prepare_df(request.files['file'])
            X, y = split_label(df, label_col)
            X = _maybe_align(X, aligner_path)

            # Load and predict
            model = load_sklearn_model(model_path)
            scores = model.predict_proba(X)
            preds = (scores >= threshold).astype(int)

            result = {
                "model": "random_forest",
                "predictions": preds.tolist(),
                "probabilities": scores.tolist(),
                "threshold": threshold,
                "n_samples": len(X),
                "n_features": X.shape[1]
            }

            if y is not None:
                from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
                result["metrics"] = {
                    "accuracy": accuracy_score(y, preds),
                    "precision": precision_score(y, preds, zero_division=0),
                    "recall": recall_score(y, preds, zero_division=0),
                    "f1": f1_score(y, preds, zero_division=0)
                }

            return jsonify(result)

        except Exception as e:
            log_error(logger, e, "RF prediction")
            return jsonify({"error": str(e)}), 500

    @app.route("/predict/xgb", methods=["POST"])
    @require_file
    def predict_xgb():
        """XGBoost model predictions."""
        try:
            # Check if model is enabled
            if not config.models.get("xgb", {}).get("enabled", True):
                return jsonify({"error": "XGBoost model is disabled"}), 503

            # Get parameters
            model_path = request.form.get("model_path") or config.models["xgb"].path
            label_col = request.form.get("label_col")
            aligner_path = request.form.get("aligner_path") or config.models["xgb"].aligner_path
            threshold = float(request.form.get("threshold", config.models["xgb"].threshold))
            is_zip = request.form.get("is_zip", "false").lower() == "true"

            if not model_path or not Path(model_path).exists():
                return jsonify({"error": f"Model not found: {model_path}"}), 404

            # Prepare data
            df = _prepare_df(request.files['file'], is_zip=is_zip)
            X, y = split_label(df, label_col)
            X = _maybe_align(X, aligner_path)

            # Load and predict
            model = load_sklearn_model(model_path)
            scores = model.predict_proba(X)
            preds = (scores >= threshold).astype(int)

            result = {
                "model": "xgboost",
                "predictions": preds.tolist(),
                "probabilities": scores.tolist(),
                "threshold": threshold,
                "n_samples": len(X),
                "n_features": X.shape[1]
            }

            if y is not None:
                from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
                result["metrics"] = {
                    "accuracy": accuracy_score(y, preds),
                    "precision": precision_score(y, preds, zero_division=0),
                    "recall": recall_score(y, preds, zero_division=0),
                    "f1": f1_score(y, preds, zero_division=0)
                }

            return jsonify(result)

        except Exception as e:
            log_error(logger, e, "XGB prediction")
            return jsonify({"error": str(e)}), 500

    @app.route("/predict/nn", methods=["POST"])
    @require_file
    def predict_nn():
        """Neural Network model predictions."""
        try:
            if not TORCH_AVAILABLE:
                return jsonify({"error": "PyTorch is not available"}), 503

            # Check if model is enabled
            if not config.models.get("nn", {}).get("enabled", True):
                return jsonify({"error": "Neural Network model is disabled"}), 503

            # Get parameters
            model_path = request.form.get("model_path") or config.models["nn"].path
            label_col = request.form.get("label_col")
            aligner_path = request.form.get("aligner_path") or config.models["nn"].aligner_path
            threshold = float(request.form.get("threshold", config.models["nn"].threshold))
            batch_size = int(request.form.get("batch_size", config.models["nn"].batch_size))

            if not model_path or not Path(model_path).exists():
                return jsonify({"error": f"Model not found: {model_path}"}), 404

            # Prepare data
            df = _prepare_df(request.files['file'])
            X, y = split_label(df, label_col)
            X = _maybe_align(X, aligner_path)

            # Build model
            input_dim = X.shape[1]
            model = ExoplanetModel(input_dim)
            state = torch.load(model_path, map_location="cpu")
            model.load_state_dict(state)
            model.eval()

            # Predict in batches
            predictions = []
            with torch.no_grad():
                X_tensor = torch.tensor(X.values, dtype=torch.float32)
                for i in range(0, len(X_tensor), batch_size):
                    batch = X_tensor[i:i+batch_size]
                    batch_pred = model(batch).squeeze(1).numpy()
                    predictions.extend(batch_pred)

            predictions = np.array(predictions)
            preds = (predictions >= threshold).astype(int)

            result = {
                "model": "neural_network",
                "predictions": preds.tolist(),
                "probabilities": predictions.tolist(),
                "threshold": threshold,
                "n_samples": len(X),
                "n_features": X.shape[1],
                "batch_size": batch_size
            }

            if y is not None:
                from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
                result["metrics"] = {
                    "accuracy": accuracy_score(y, preds),
                    "precision": precision_score(y, preds, zero_division=0),
                    "recall": recall_score(y, preds, zero_division=0),
                    "f1": f1_score(y, preds, zero_division=0)
                }

            return jsonify(result)

        except Exception as e:
            log_error(logger, e, "NN prediction")
            return jsonify({"error": str(e)}), 500

    @app.route("/predict/ensemble", methods=["POST"])
    @require_file
    def predict_ensemble():
        """Ensemble model predictions combining multiple models."""
        try:
            # Get parameters
            models_to_use = request.form.get("models", "rf,xgb,nn").split(",")
            weights = request.form.get("weights")
            if weights:
                weights = [float(w) for w in weights.split(",")]
            voting = request.form.get("voting", "soft")

            # Prepare data once
            df = _prepare_df(request.files['file'])
            label_col = request.form.get("label_col")
            X, y = split_label(df, label_col)

            # Collect predictions from each model
            all_predictions = {}
            all_probabilities = {}

            for model_name in models_to_use:
                if model_name not in config.models:
                    logger.warning(f"Model {model_name} not configured")
                    continue

                model_config = config.models[model_name]
                if not model_config.enabled or not model_config.path:
                    logger.warning(f"Model {model_name} not available")
                    continue

                try:
                    # Align features for this model
                    X_aligned = _maybe_align(X, model_config.aligner_path)

                    if model_name in ["rf", "xgb"]:
                        model = load_sklearn_model(model_config.path)
                        proba = model.predict_proba(X_aligned)
                    elif model_name == "nn" and TORCH_AVAILABLE:
                        model = ExoplanetModel(X_aligned.shape[1])
                        state = torch.load(model_config.path, map_location="cpu")
                        model.load_state_dict(state)
                        model.eval()
                        with torch.no_grad():
                            X_tensor = torch.tensor(X_aligned.values, dtype=torch.float32)
                            proba = model(X_tensor).squeeze(1).numpy()
                    else:
                        continue

                    all_probabilities[model_name] = proba
                    all_predictions[model_name] = (proba >= model_config.threshold).astype(int)

                except Exception as e:
                    logger.error(f"Failed to get predictions from {model_name}: {e}")

            if not all_probabilities:
                return jsonify({"error": "No models available for ensemble"}), 503

            # Combine predictions
            if voting == "soft":
                # Average probabilities
                proba_array = np.array(list(all_probabilities.values()))
                if weights:
                    ensemble_proba = np.average(proba_array, axis=0, weights=weights[:len(proba_array)])
                else:
                    ensemble_proba = np.mean(proba_array, axis=0)
                ensemble_pred = (ensemble_proba >= 0.5).astype(int)
            else:  # hard voting
                # Majority vote
                pred_array = np.array(list(all_predictions.values()))
                if weights:
                    ensemble_pred = np.average(pred_array, axis=0, weights=weights[:len(pred_array)])
                    ensemble_pred = (ensemble_pred >= 0.5).astype(int)
                else:
                    ensemble_pred = np.round(np.mean(pred_array, axis=0)).astype(int)
                ensemble_proba = ensemble_pred.astype(float)

            result = {
                "model": "ensemble",
                "predictions": ensemble_pred.tolist(),
                "probabilities": ensemble_proba.tolist(),
                "models_used": list(all_probabilities.keys()),
                "voting": voting,
                "n_samples": len(X),
                "individual_predictions": {
                    name: preds.tolist()
                    for name, preds in all_predictions.items()
                }
            }

            if y is not None:
                from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
                result["metrics"] = {
                    "accuracy": accuracy_score(y, ensemble_pred),
                    "precision": precision_score(y, ensemble_pred, zero_division=0),
                    "recall": recall_score(y, ensemble_pred, zero_division=0),
                    "f1": f1_score(y, ensemble_pred, zero_division=0)
                }

            return jsonify(result)

        except Exception as e:
            log_error(logger, e, "ensemble prediction")
            return jsonify({"error": str(e)}), 500

    @app.route("/predict", methods=["POST"])
    @require_file
    def predict_all():
        """Get predictions from all available models."""
        try:
            # Prepare data once
            df = _prepare_df(request.files['file'])
            label_col = request.form.get("label_col")
            X, y = split_label(df, label_col)

            results = {
                "timestamp": datetime.utcnow().isoformat(),
                "n_samples": len(X),
                "models": {}
            }

            # Try each model
            for model_name in ["rf", "xgb", "nn"]:
                if model_name not in config.models:
                    continue

                model_config = config.models[model_name]
                if not model_config.enabled or not model_config.path:
                    results["models"][model_name] = {"error": "Model not configured"}
                    continue

                try:
                    X_aligned = _maybe_align(X, model_config.aligner_path)

                    if model_name in ["rf", "xgb"]:
                        model = load_sklearn_model(model_config.path)
                        proba = model.predict_proba(X_aligned)
                    elif model_name == "nn" and TORCH_AVAILABLE:
                        model = ExoplanetModel(X_aligned.shape[1])
                        state = torch.load(model_config.path, map_location="cpu")
                        model.load_state_dict(state)
                        model.eval()
                        with torch.no_grad():
                            X_tensor = torch.tensor(X_aligned.values, dtype=torch.float32)
                            proba = model(X_tensor).squeeze(1).numpy()
                    else:
                        results["models"][model_name] = {"error": "Model type not available"}
                        continue

                    preds = (proba >= model_config.threshold).astype(int)

                    results["models"][model_name] = {
                        "predictions": preds.tolist(),
                        "probabilities": proba.tolist(),
                        "threshold": model_config.threshold
                    }

                    if y is not None:
                        from sklearn.metrics import accuracy_score
                        results["models"][model_name]["accuracy"] = accuracy_score(y, preds)

                except Exception as e:
                    logger.error(f"Failed to get predictions from {model_name}: {e}")
                    results["models"][model_name] = {"error": str(e)}

            return jsonify(results)

        except Exception as e:
            log_error(logger, e, "multi-model prediction")
            return jsonify({"error": str(e)}), 500

    @app.route("/batch", methods=["POST"])
    def batch_predict():
        """Process multiple files in a single request."""
        try:
            if 'files' not in request.files:
                return jsonify({"error": "No files provided"}), 400

            files = request.files.getlist('files')
            model_type = request.form.get("model", "ensemble")

            results = {
                "timestamp": datetime.utcnow().isoformat(),
                "model": model_type,
                "files": []
            }

            for file in files:
                if file.filename == '':
                    continue

                try:
                    # Process each file
                    df = _prepare_df(file)
                    X, _ = split_label(df, None)

                    # Get predictions based on model type
                    if model_type == "ensemble":
                        # Use ensemble for batch
                        # ... (similar to ensemble endpoint logic)
                        pass
                    else:
                        # Use specific model
                        # ... (similar to individual model logic)
                        pass

                    results["files"].append({
                        "filename": file.filename,
                        "status": "success",
                        "n_samples": len(X)
                        # Add predictions here
                    })

                except Exception as e:
                    results["files"].append({
                        "filename": file.filename,
                        "status": "error",
                        "error": str(e)
                    })

            return jsonify(results)

        except Exception as e:
            log_error(logger, e, "batch prediction")
            return jsonify({"error": str(e)}), 500

    logger.info(f"Application created with config: {config.api}")
    return app


def run_server(config: Optional[Config] = None):
    """Run the Flask development server."""
    if config is None:
        config = get_config()

    app = create_app(config)

    logger.info(f"Starting server on {config.api.host}:{config.api.port}")
    app.run(
        host=config.api.host,
        port=config.api.port,
        debug=config.api.debug
    )


if __name__ == "__main__":
    run_server()