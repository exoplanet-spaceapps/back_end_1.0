"""
Enhanced Flask application with middleware, caching, and OpenAPI documentation.
"""

import os
import time
from datetime import datetime
from typing import Dict, Any, Optional

from flask import Flask, request, jsonify, g
from flask_cors import CORS
import pandas as pd
import numpy as np

from .config import Config
from .logger import get_logger, setup_logging
from .io_utils import read_csv_bytes, read_csv_folder_from_zip, basic_clean, drop_constant_and_all_nan
from .preprocess import FeatureAligner, create_feature_pipeline
from .models import load_sklearn_model, load_torch_model, predict_sklearn, predict_torch, ensemble_predict
from .middleware import (
    error_handler,
    validate_file_upload,
    validate_form_params,
    rate_limit,
    log_request,
    timing_middleware
)
from .cache import get_model_cache, get_prediction_cache
from .swagger import setup_swagger

logger = get_logger(__name__)

# Global request metrics
request_metrics = {
    "total": 0,
    "success": 0,
    "failed": 0,
    "start_time": time.time()
}


def create_app(config_file: Optional[str] = None) -> Flask:
    """
    Create and configure the Flask application.

    Args:
        config_file: Path to configuration file

    Returns:
        Configured Flask application
    """
    # Initialize configuration
    if config_file:
        Config.load_from_file(config_file)

    # Setup logging
    setup_logging(
        level=Config.get("logging.level", "INFO"),
        log_file=Config.get("logging.file_path", None)
    )

    # Create Flask app
    app = Flask(__name__)

    # Configure CORS
    if Config.get("api.enable_cors", True):
        cors_origins = Config.get("api.cors_origins", "*")
        CORS(app, origins=cors_origins)

    # Setup Swagger/OpenAPI documentation
    setup_swagger(app)

    # Before request middleware
    @app.before_request
    def before_request():
        """Track request start time and increment counter."""
        g.start_time = time.time()
        request_metrics["total"] += 1

    # After request middleware
    @app.after_request
    def after_request(response):
        """Add response headers and track metrics."""
        # Add response time header
        if hasattr(g, 'start_time'):
            elapsed = time.time() - g.start_time
            response.headers['X-Response-Time'] = f"{elapsed:.3f}s"

        # Track success/failure
        if response.status_code < 400:
            request_metrics["success"] += 1
        else:
            request_metrics["failed"] += 1

        # Add cache headers
        response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Expires'] = '0'

        return response

    # Health check endpoint
    @app.route('/health', methods=['GET'])
    @error_handler
    @timing_middleware
    def health_check():
        """Check API health and model availability."""
        models_status = {
            "rf": Config.get("models.rf.enabled", False),
            "xgb": Config.get("models.xgb.enabled", False),
            "nn": Config.get("models.nn.enabled", False)
        }

        # Check if at least one model is available
        status = "healthy" if any(models_status.values()) else "degraded"

        return jsonify({
            "status": status,
            "timestamp": datetime.utcnow().isoformat(),
            "models": models_status,
            "version": "1.0.0"
        })

    # Service info endpoint
    @app.route('/info', methods=['GET'])
    @error_handler
    @timing_middleware
    def service_info():
        """Get service information and capabilities."""
        return jsonify({
            "name": "Exoplanet Prediction API",
            "version": "1.0.0",
            "description": "Machine learning API for exoplanet prediction",
            "capabilities": [
                "Random Forest predictions",
                "XGBoost predictions",
                "Neural Network predictions",
                "Ensemble predictions",
                "Batch processing",
                "Model caching",
                "Rate limiting"
            ],
            "models": {
                "rf": {
                    "enabled": Config.get("models.rf.enabled", False),
                    "type": "RandomForestClassifier",
                    "cached": get_model_cache()._cache.get("rf") is not None
                },
                "xgb": {
                    "enabled": Config.get("models.xgb.enabled", False),
                    "type": "XGBClassifier",
                    "cached": get_model_cache()._cache.get("xgb") is not None
                },
                "nn": {
                    "enabled": Config.get("models.nn.enabled", False),
                    "type": "PyTorch Neural Network",
                    "cached": get_model_cache()._cache.get("nn") is not None
                }
            }
        })

    # Metrics endpoint
    @app.route('/metrics', methods=['GET'])
    @error_handler
    @timing_middleware
    def metrics():
        """Get performance metrics and cache statistics."""
        model_cache = get_model_cache()
        prediction_cache = get_prediction_cache()

        # Clean up expired entries
        model_cache.cleanup_expired()
        prediction_cache.cleanup_expired()

        uptime = time.time() - request_metrics["start_time"]

        return jsonify({
            "cache": {
                "model_cache": model_cache.get_stats(),
                "prediction_cache": {
                    "size": len(prediction_cache._cache),
                    "max_size": prediction_cache.max_size
                }
            },
            "requests": request_metrics,
            "uptime_seconds": uptime,
            "requests_per_second": request_metrics["total"] / uptime if uptime > 0 else 0
        })

    # Data validation endpoint
    @app.route('/validate', methods=['POST'])
    @error_handler
    @rate_limit()
    @log_request()
    @validate_file_upload(allowed_extensions=['.csv', '.zip'], max_size=Config.get("api.max_file_size", 100*1024*1024))
    @timing_middleware
    def validate_data():
        """Validate uploaded data without making predictions."""
        file = request.files['file']
        is_zip = request.form.get('is_zip', 'false').lower() == 'true'

        # Read data
        if is_zip:
            file_bytes = file.read()
            df = read_csv_folder_from_zip(file_bytes)
        else:
            df = read_csv_bytes(file.read(), file.filename)

        # Basic validation
        warnings = []

        # Check for nulls
        null_count = df.isnull().sum().sum()
        if null_count > 0:
            warnings.append(f"Found {null_count} null values")

        # Check for infinity
        inf_count = np.isinf(df.select_dtypes(include=[np.number])).sum().sum()
        if inf_count > 0:
            warnings.append(f"Found {inf_count} infinity values")

        # Check for constant columns
        constant_cols = [col for col in df.columns if df[col].nunique() == 1]
        if constant_cols:
            warnings.append(f"Found {len(constant_cols)} constant columns: {constant_cols[:5]}")

        return jsonify({
            "valid": True,
            "n_samples": len(df),
            "n_features": len(df.columns),
            "columns": df.columns.tolist(),
            "warnings": warnings
        })

    # Random Forest prediction endpoint
    @app.route('/predict/rf', methods=['POST'])
    @error_handler
    @rate_limit()
    @log_request()
    @validate_file_upload(allowed_extensions=['.csv', '.zip'], max_size=Config.get("api.max_file_size", 100*1024*1024))
    @validate_form_params(
        optional=['model_path', 'aligner_path', 'label_col', 'threshold'],
        types={'threshold': float}
    )
    @timing_middleware
    def predict_rf():
        """Random Forest prediction endpoint."""
        return _handle_prediction('rf', load_sklearn_model, predict_sklearn)

    # XGBoost prediction endpoint
    @app.route('/predict/xgb', methods=['POST'])
    @error_handler
    @rate_limit()
    @log_request()
    @validate_file_upload(allowed_extensions=['.csv', '.zip'], max_size=Config.get("api.max_file_size", 100*1024*1024))
    @validate_form_params(
        optional=['model_path', 'aligner_path', 'label_col', 'threshold', 'is_zip'],
        types={'threshold': float, 'is_zip': bool}
    )
    @timing_middleware
    def predict_xgb():
        """XGBoost prediction endpoint."""
        return _handle_prediction('xgb', load_sklearn_model, predict_sklearn)

    # Neural Network prediction endpoint
    @app.route('/predict/nn', methods=['POST'])
    @error_handler
    @rate_limit()
    @log_request()
    @validate_file_upload(allowed_extensions=['.csv'], max_size=Config.get("api.max_file_size", 100*1024*1024))
    @validate_form_params(
        optional=['model_path', 'aligner_path', 'label_col', 'threshold', 'batch_size'],
        types={'threshold': float, 'batch_size': int}
    )
    @timing_middleware
    def predict_nn():
        """Neural Network prediction endpoint."""
        form_data = g.validated_form
        batch_size = form_data.get('batch_size', Config.get("models.nn.batch_size", 1024))

        return _handle_prediction(
            'nn',
            load_torch_model,
            lambda model, X: predict_torch(model, X, batch_size=batch_size)
        )

    # Ensemble prediction endpoint
    @app.route('/predict/ensemble', methods=['POST'])
    @error_handler
    @rate_limit()
    @log_request()
    @validate_file_upload(allowed_extensions=['.csv'], max_size=Config.get("api.max_file_size", 100*1024*1024))
    @validate_form_params(
        optional=['models', 'weights', 'voting', 'label_col'],
        types={'voting': str}
    )
    @timing_middleware
    def predict_ensemble():
        """Ensemble prediction endpoint."""
        file = request.files['file']
        form_data = g.validated_form

        # Read and preprocess data
        df = read_csv_bytes(file.read(), file.filename)
        df = basic_clean(df)
        df = drop_constant_and_all_nan(df)

        # Get parameters
        model_names = form_data.get('models', 'rf,xgb,nn').split(',')
        weights_str = form_data.get('weights', None)
        weights = [float(w) for w in weights_str.split(',')] if weights_str else None
        voting = form_data.get('voting', 'soft')
        label_col = form_data.get('label_col', None)

        # Check cache
        cache_key = f"ensemble_{','.join(model_names)}_{voting}"
        prediction_cache = get_prediction_cache()
        cached_result = prediction_cache.get(df, cache_key, weights=weights)
        if cached_result:
            return jsonify(cached_result)

        # Load models from cache
        models = {}
        model_cache = get_model_cache()

        for name in model_names:
            if name == 'rf':
                model_path = Config.get("models.rf.path")
                models[name] = model_cache.get(model_path, load_sklearn_model)
            elif name == 'xgb':
                model_path = Config.get("models.xgb.path")
                models[name] = model_cache.get(model_path, load_sklearn_model)
            elif name == 'nn':
                model_path = Config.get("models.nn.path")
                models[name] = model_cache.get(model_path, load_torch_model)

        # Prepare features
        X = df.drop(columns=[label_col]) if label_col and label_col in df.columns else df
        y_true = df[label_col].values if label_col and label_col in df.columns else None

        # Make ensemble predictions
        predictions, probabilities, individual_preds = ensemble_predict(
            models, X, weights=weights, voting=voting
        )

        # Calculate metrics
        metrics = None
        if y_true is not None:
            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
            metrics = {
                "accuracy": accuracy_score(y_true, predictions),
                "precision": precision_score(y_true, predictions, average='weighted'),
                "recall": recall_score(y_true, predictions, average='weighted'),
                "f1": f1_score(y_true, predictions, average='weighted')
            }

        result = {
            "model": "ensemble",
            "models_used": list(models.keys()),
            "predictions": predictions.tolist(),
            "probabilities": probabilities.tolist() if probabilities is not None else None,
            "voting": voting,
            "weights": weights,
            "n_samples": len(X),
            "n_features": len(X.columns),
            "metrics": metrics,
            "individual_predictions": {
                name: {
                    "predictions": preds["predictions"].tolist(),
                    "probabilities": preds["probabilities"].tolist() if preds["probabilities"] is not None else None
                }
                for name, preds in individual_preds.items()
            }
        }

        # Cache result
        prediction_cache.put(df, cache_key, result, weights=weights)

        return jsonify(result)

    # Batch processing endpoint
    @app.route('/batch', methods=['POST'])
    @error_handler
    @rate_limit()
    @log_request()
    @timing_middleware
    def batch_process():
        """Process multiple files in a batch."""
        if 'files' not in request.files:
            return jsonify({"error": "No files uploaded"}), 400

        files = request.files.getlist('files')
        model_type = request.form.get('model', 'ensemble')

        results = []
        successful = 0
        failed = 0

        for file in files:
            try:
                # Process each file based on model type
                if model_type == 'rf':
                    result = _process_single_file(file, 'rf', load_sklearn_model, predict_sklearn)
                elif model_type == 'xgb':
                    result = _process_single_file(file, 'xgb', load_sklearn_model, predict_sklearn)
                elif model_type == 'nn':
                    result = _process_single_file(file, 'nn', load_torch_model, predict_torch)
                else:  # ensemble
                    # Simplified ensemble for batch
                    result = _process_single_file(file, 'rf', load_sklearn_model, predict_sklearn)

                results.append({
                    "filename": file.filename,
                    "status": "success",
                    "result": result
                })
                successful += 1
            except Exception as e:
                results.append({
                    "filename": file.filename,
                    "status": "failed",
                    "error": str(e)
                })
                failed += 1
                logger.error(f"Batch processing failed for {file.filename}: {e}")

        return jsonify({
            "results": results,
            "summary": {
                "total_files": len(files),
                "successful": successful,
                "failed": failed
            }
        })

    def _handle_prediction(model_name: str, load_func: callable, predict_func: callable):
        """
        Common handler for prediction endpoints.

        Args:
            model_name: Name of the model ('rf', 'xgb', 'nn')
            load_func: Function to load the model
            predict_func: Function to make predictions

        Returns:
            JSON response with predictions
        """
        file = request.files['file']
        form_data = g.validated_form

        # Read data based on format
        is_zip = form_data.get('is_zip', False)
        if is_zip:
            file_bytes = file.read()
            df = read_csv_folder_from_zip(file_bytes)
        else:
            df = read_csv_bytes(file.read(), file.filename)

        # Clean data
        df = basic_clean(df)
        df = drop_constant_and_all_nan(df)

        # Get parameters
        model_path = form_data.get('model_path', Config.get(f"models.{model_name}.path"))
        aligner_path = form_data.get('aligner_path', Config.get(f"models.{model_name}.aligner_path"))
        label_col = form_data.get('label_col', None)
        threshold = form_data.get('threshold', Config.get(f"models.{model_name}.threshold", 0.5))

        # Check prediction cache
        prediction_cache = get_prediction_cache()
        cached_result = prediction_cache.get(df, model_name, threshold=threshold)
        if cached_result:
            logger.info(f"Using cached prediction for {model_name}")
            return jsonify(cached_result)

        # Load model from cache
        model_cache = get_model_cache()
        model = model_cache.get(model_path, load_func, ttl=3600)
        if model is None:
            return jsonify({"error": f"Failed to load {model_name} model"}), 500

        # Load aligner if provided
        aligner = None
        if aligner_path:
            try:
                aligner = FeatureAligner.load(aligner_path)
            except Exception as e:
                logger.warning(f"Failed to load aligner: {e}")

        # Prepare features
        X = df.drop(columns=[label_col]) if label_col and label_col in df.columns else df
        y_true = df[label_col].values if label_col and label_col in df.columns else None

        # Apply aligner if available
        if aligner:
            X = aligner.transform(X)

        # Make predictions
        predictions = predict_func(model, X)

        # Get probabilities if available
        probabilities = None
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(X)[:, 1]
        elif hasattr(predictions, 'probabilities'):
            probabilities = predictions.probabilities

        # Apply threshold
        if probabilities is not None and threshold != 0.5:
            predictions = (probabilities >= threshold).astype(int)

        # Calculate metrics if labels provided
        metrics = None
        if y_true is not None:
            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
            metrics = {
                "accuracy": accuracy_score(y_true, predictions),
                "precision": precision_score(y_true, predictions, average='weighted', zero_division=0),
                "recall": recall_score(y_true, predictions, average='weighted', zero_division=0),
                "f1": f1_score(y_true, predictions, average='weighted', zero_division=0)
            }

        result = {
            "model": model_name,
            "predictions": predictions.tolist(),
            "probabilities": probabilities.tolist() if probabilities is not None else None,
            "threshold": threshold,
            "n_samples": len(X),
            "n_features": len(X.columns),
            "metrics": metrics
        }

        # Cache result
        prediction_cache.put(df, model_name, result, threshold=threshold)

        return jsonify(result)

    def _process_single_file(file, model_name: str, load_func: callable, predict_func: callable):
        """Process a single file for batch processing."""
        # Read and clean data
        df = read_csv_bytes(file.read(), file.filename)
        df = basic_clean(df)
        df = drop_constant_and_all_nan(df)

        # Load model from cache
        model_cache = get_model_cache()
        model_path = Config.get(f"models.{model_name}.path")
        model = model_cache.get(model_path, load_func)

        if model is None:
            raise ValueError(f"Failed to load {model_name} model")

        # Make predictions
        predictions = predict_func(model, df)

        return {
            "model": model_name,
            "predictions": predictions.tolist(),
            "n_samples": len(df),
            "n_features": len(df.columns)
        }

    # Cache management endpoints
    @app.route('/cache/clear', methods=['POST'])
    @error_handler
    @rate_limit()
    def clear_cache():
        """Clear all caches."""
        model_cache = get_model_cache()
        prediction_cache = get_prediction_cache()

        model_cache.clear()
        prediction_cache.clear()

        return jsonify({
            "message": "All caches cleared",
            "timestamp": datetime.utcnow().isoformat()
        })

    @app.route('/cache/cleanup', methods=['POST'])
    @error_handler
    def cleanup_cache():
        """Clean up expired cache entries."""
        model_cache = get_model_cache()
        prediction_cache = get_prediction_cache()

        model_expired = model_cache.cleanup_expired()
        prediction_expired = prediction_cache.cleanup_expired()

        return jsonify({
            "model_cache_cleaned": model_expired,
            "prediction_cache_cleaned": prediction_expired,
            "timestamp": datetime.utcnow().isoformat()
        })

    return app


if __name__ == '__main__':
    # Load config from environment or file
    config_file = os.environ.get('CONFIG_FILE', 'config.json')
    app = create_app(config_file)

    # Run development server
    app.run(
        host=Config.get("api.host", "0.0.0.0"),
        port=Config.get("api.port", 5000),
        debug=Config.get("api.debug", False)
    )