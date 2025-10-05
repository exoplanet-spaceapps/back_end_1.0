"""Model loading and prediction utilities for various ML frameworks."""

from __future__ import annotations
from typing import Optional, Dict, Any, Union, Callable, List
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import json
from abc import ABC, abstractmethod
from .preprocess import FeatureAligner
from .logger import get_logger

logger = get_logger(__name__)

# Optional imports for ML frameworks
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    nn = None
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not available - neural network models will not work")

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBClassifier = None
    XGBOOST_AVAILABLE = False
    logger.warning("XGBoost not available")

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.base import BaseEstimator
    SKLEARN_AVAILABLE = True
except ImportError:
    RandomForestClassifier = None
    BaseEstimator = object
    SKLEARN_AVAILABLE = False
    logger.warning("scikit-learn not available")


class ModelLoadError(Exception):
    """Exception raised when model loading fails."""
    pass


class PredictionError(Exception):
    """Exception raised when prediction fails."""
    pass


class BaseModel(ABC):
    """Abstract base class for all models."""

    def __init__(self, model_path: Optional[Union[str, Path]] = None):
        """
        Initialize base model.

        Args:
            model_path: Path to saved model
        """
        self.model_path = Path(model_path) if model_path else None
        self.model = None
        self.metadata: Dict[str, Any] = {}

    @abstractmethod
    def load(self, path: Union[str, Path]) -> None:
        """Load model from file."""
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions on input data."""
        pass

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Get prediction probabilities."""
        pass

    def validate_input(self, X: pd.DataFrame) -> None:
        """
        Validate input data.

        Args:
            X: Input features

        Raises:
            ValueError: If validation fails
        """
        if X.empty:
            raise ValueError("Input DataFrame is empty")
        if X.isna().all().all():
            raise ValueError("Input contains only NaN values")
        logger.debug(f"Input validation passed - Shape: {X.shape}")


class SklearnModel(BaseModel):
    """Wrapper for scikit-learn models."""

    def __init__(self, model_path: Optional[Union[str, Path]] = None):
        """Initialize sklearn model wrapper."""
        super().__init__(model_path)
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn is not installed")

    def load(self, path: Union[str, Path]) -> None:
        """
        Load scikit-learn model from file.

        Args:
            path: Path to model file

        Raises:
            ModelLoadError: If loading fails
        """
        path = Path(path)
        if not path.exists():
            raise ModelLoadError(f"Model file not found: {path}")

        logger.info(f"Loading sklearn model from {path}")
        try:
            self.model = joblib.load(path)

            # Store model metadata
            self.metadata = {
                "type": type(self.model).__name__,
                "path": str(path),
                "n_features": getattr(self.model, "n_features_in_", None),
                "classes": getattr(self.model, "classes_", None)
            }
            logger.info(f"Successfully loaded {self.metadata['type']} model")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise ModelLoadError(f"Failed to load model from {path}: {str(e)}")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions using sklearn model.

        Args:
            X: Input features

        Returns:
            Prediction array

        Raises:
            PredictionError: If prediction fails
        """
        if self.model is None:
            raise PredictionError("Model not loaded")

        self.validate_input(X)
        logger.debug(f"Making predictions on shape {X.shape}")

        try:
            predictions = self.model.predict(X)
            logger.debug(f"Predictions shape: {predictions.shape}")
            return predictions
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            raise PredictionError(f"Prediction failed: {str(e)}")

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Get prediction probabilities.

        Args:
            X: Input features

        Returns:
            Probability array

        Raises:
            PredictionError: If prediction fails
        """
        if self.model is None:
            raise PredictionError("Model not loaded")

        self.validate_input(X)
        logger.debug(f"Getting prediction probabilities for shape {X.shape}")

        try:
            if hasattr(self.model, "predict_proba"):
                proba = self.model.predict_proba(X)
                # For binary classification, return positive class probabilities
                if proba.ndim == 2 and proba.shape[1] == 2:
                    return proba[:, 1]
                return proba.ravel()
            elif hasattr(self.model, "decision_function"):
                # Use decision function as proxy for probability
                scores = self.model.decision_function(X)
                # Apply sigmoid to convert to probabilities
                return 1 / (1 + np.exp(-scores))
            else:
                # Fall back to predictions
                logger.warning("Model doesn't support probability predictions, using binary predictions")
                return self.predict(X).astype(float)
        except Exception as e:
            logger.error(f"Probability prediction failed: {e}")
            raise PredictionError(f"Probability prediction failed: {str(e)}")


class TorchModel(BaseModel):
    """Wrapper for PyTorch models."""

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        model_builder: Optional[Callable] = None,
        device: str = "cpu"
    ):
        """
        Initialize PyTorch model wrapper.

        Args:
            model_path: Path to saved model state dict
            model_builder: Function to build model architecture
            device: Device to use for inference
        """
        super().__init__(model_path)
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is not installed")

        self.model_builder = model_builder
        self.device = torch.device(device)
        self.input_dim: Optional[int] = None

    def load(
        self,
        path: Union[str, Path],
        input_dim: Optional[int] = None
    ) -> None:
        """
        Load PyTorch model from file.

        Args:
            path: Path to model state dict
            input_dim: Input dimension for model

        Raises:
            ModelLoadError: If loading fails
        """
        path = Path(path)
        if not path.exists():
            raise ModelLoadError(f"Model file not found: {path}")

        if self.model_builder is None:
            raise ModelLoadError("Model builder function not provided")

        logger.info(f"Loading PyTorch model from {path}")
        try:
            # Load state dict
            state_dict = torch.load(path, map_location=self.device)

            # Infer input dimension if not provided
            if input_dim is None:
                # Try to infer from first layer
                first_layer_key = next(iter(state_dict.keys()))
                if "weight" in first_layer_key:
                    input_dim = state_dict[first_layer_key].shape[1]
                else:
                    raise ModelLoadError("Cannot infer input dimension from state dict")

            self.input_dim = input_dim

            # Build model
            self.model = self.model_builder(input_dim)
            self.model.load_state_dict(state_dict)
            self.model.to(self.device)
            self.model.eval()

            self.metadata = {
                "type": "PyTorch",
                "path": str(path),
                "input_dim": input_dim,
                "device": str(self.device),
                "n_parameters": sum(p.numel() for p in self.model.parameters())
            }
            logger.info(f"Successfully loaded PyTorch model with {self.metadata['n_parameters']} parameters")
        except Exception as e:
            logger.error(f"Failed to load PyTorch model: {e}")
            raise ModelLoadError(f"Failed to load model from {path}: {str(e)}")

    def predict(self, X: pd.DataFrame, batch_size: int = 1024) -> np.ndarray:
        """
        Make predictions using PyTorch model.

        Args:
            X: Input features
            batch_size: Batch size for inference

        Returns:
            Prediction array

        Raises:
            PredictionError: If prediction fails
        """
        if self.model is None:
            raise PredictionError("Model not loaded")

        self.validate_input(X)
        logger.debug(f"Making PyTorch predictions on shape {X.shape}")

        try:
            self.model.eval()
            predictions = []

            # Convert to tensor
            X_tensor = torch.tensor(X.values, dtype=torch.float32)

            # Process in batches
            with torch.no_grad():
                for i in range(0, len(X_tensor), batch_size):
                    batch = X_tensor[i:i+batch_size].to(self.device)
                    batch_pred = self.model(batch)

                    # Handle different output shapes
                    if batch_pred.ndim > 1 and batch_pred.shape[1] == 1:
                        batch_pred = batch_pred.squeeze(1)

                    predictions.append(batch_pred.cpu().numpy())

            predictions = np.concatenate(predictions)
            logger.debug(f"Predictions shape: {predictions.shape}")
            return predictions
        except Exception as e:
            logger.error(f"PyTorch prediction failed: {e}")
            raise PredictionError(f"Prediction failed: {str(e)}")

    def predict_proba(self, X: pd.DataFrame, batch_size: int = 1024) -> np.ndarray:
        """
        Get prediction probabilities.

        For PyTorch models, this assumes the model outputs logits or probabilities.

        Args:
            X: Input features
            batch_size: Batch size for inference

        Returns:
            Probability array
        """
        predictions = self.predict(X, batch_size)

        # Check if outputs are already probabilities (between 0 and 1)
        if predictions.min() >= 0 and predictions.max() <= 1:
            return predictions

        # Apply sigmoid to convert logits to probabilities
        return 1 / (1 + np.exp(-predictions))


def load_sklearn_model(model_path: Union[str, Path]) -> SklearnModel:
    """
    Load a scikit-learn model.

    Args:
        model_path: Path to model file

    Returns:
        Loaded SklearnModel instance
    """
    model = SklearnModel()
    model.load(model_path)
    return model


def load_torch_model(
    model_path: Union[str, Path],
    model_builder: Callable,
    input_dim: Optional[int] = None,
    device: str = "cpu"
) -> TorchModel:
    """
    Load a PyTorch model.

    Args:
        model_path: Path to model state dict
        model_builder: Function to build model architecture
        input_dim: Input dimension for model
        device: Device for inference

    Returns:
        Loaded TorchModel instance
    """
    model = TorchModel(model_builder=model_builder, device=device)
    model.load(model_path, input_dim)
    return model


def predict_sklearn(model, X_df: pd.DataFrame) -> np.ndarray:
    """
    Legacy function for sklearn predictions.

    Args:
        model: Sklearn model or SklearnModel wrapper
        X_df: Input features

    Returns:
        Probability predictions
    """
    if isinstance(model, SklearnModel):
        return model.predict_proba(X_df)

    # Handle raw sklearn models
    logger.debug(f"Making predictions with {type(model).__name__}")
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_df)
        if proba.ndim == 2 and proba.shape[1] > 1:
            return proba[:, 1]
        return proba.ravel()
    elif hasattr(model, "decision_function"):
        score = model.decision_function(X_df)
        return 1 / (1 + np.exp(-score))
    else:
        return model.predict(X_df).astype(float)


def predict_torch(
    model,
    X_df: pd.DataFrame,
    batch_size: int = 1024
) -> np.ndarray:
    """
    Legacy function for PyTorch predictions.

    Args:
        model: PyTorch model or TorchModel wrapper
        X_df: Input features
        batch_size: Batch size for inference

    Returns:
        Probability predictions
    """
    if isinstance(model, TorchModel):
        return model.predict_proba(X_df, batch_size)

    # Handle raw PyTorch models
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is not available")

    logger.debug(f"Making PyTorch predictions on shape {X_df.shape}")
    model.eval()
    with torch.no_grad():
        X = torch.tensor(X_df.values, dtype=torch.float32)
        out = model(X)
        if out.ndim > 1 and out.shape[1] == 1:
            out = out.squeeze(1)
        return out.numpy()


def align_features(
    X_df: pd.DataFrame,
    aligner_path: Optional[Union[str, Path]]
) -> pd.DataFrame:
    """
    Align features using saved FeatureAligner.

    Args:
        X_df: Input features
        aligner_path: Path to saved aligner

    Returns:
        Aligned DataFrame
    """
    if aligner_path and Path(aligner_path).exists():
        logger.debug(f"Aligning features using {aligner_path}")
        fa = FeatureAligner.load(aligner_path)
        return fa.transform(X_df)
    return X_df


class ModelEnsemble:
    """Ensemble of multiple models for improved predictions."""

    def __init__(
        self,
        models: List[BaseModel],
        weights: Optional[List[float]] = None,
        voting: str = "soft"
    ):
        """
        Initialize model ensemble.

        Args:
            models: List of models to ensemble
            weights: Optional weights for each model
            voting: Voting strategy ('soft' for probabilities, 'hard' for predictions)
        """
        self.models = models
        self.weights = weights or [1.0] * len(models)
        self.voting = voting

        if len(self.models) != len(self.weights):
            raise ValueError("Number of models and weights must match")

        # Normalize weights
        total_weight = sum(self.weights)
        self.weights = [w / total_weight for w in self.weights]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make ensemble predictions.

        Args:
            X: Input features

        Returns:
            Ensemble predictions
        """
        if self.voting == "hard":
            predictions = []
            for model, weight in zip(self.models, self.weights):
                pred = model.predict(X)
                predictions.append(pred)

            # Weighted voting
            predictions = np.array(predictions)
            weighted_votes = np.average(predictions, axis=0, weights=self.weights)
            return (weighted_votes >= 0.5).astype(int)

        else:  # soft voting
            return (self.predict_proba(X) >= 0.5).astype(int)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Get ensemble probability predictions.

        Args:
            X: Input features

        Returns:
            Ensemble probabilities
        """
        probabilities = []
        for model in self.models:
            proba = model.predict_proba(X)
            probabilities.append(proba)

        # Weighted average of probabilities
        probabilities = np.array(probabilities)
        ensemble_proba = np.average(probabilities, axis=0, weights=self.weights)

        logger.debug(f"Ensemble prediction from {len(self.models)} models")
        return ensemble_proba


def create_model_registry() -> Dict[str, type]:
    """
    Create a registry of available model types.

    Returns:
        Dictionary mapping model names to classes
    """
    registry = {}

    if SKLEARN_AVAILABLE:
        registry["sklearn"] = SklearnModel
        registry["rf"] = SklearnModel
        registry["xgb"] = SklearnModel

    if TORCH_AVAILABLE:
        registry["torch"] = TorchModel
        registry["pytorch"] = TorchModel
        registry["nn"] = TorchModel

    return registry