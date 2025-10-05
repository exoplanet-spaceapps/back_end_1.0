"""Unit tests for models module."""

import pytest
import numpy as np
import pandas as pd
import tempfile
from pathlib import Path
import sys
import os
import joblib
from unittest.mock import Mock, patch

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from back_end_1_0.models import (
    ModelLoadError,
    PredictionError,
    BaseModel,
    SklearnModel,
    TorchModel,
    ModelEnsemble,
    load_sklearn_model,
    load_torch_model,
    predict_sklearn,
    predict_torch,
    align_features,
    create_model_registry
)

# Import conditionally available packages
try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class TestBaseModel:
    """Test BaseModel abstract class."""

    def test_validate_input_valid(self):
        """Test input validation with valid DataFrame."""
        class DummyModel(BaseModel):
            def load(self, path): pass
            def predict(self, X): pass
            def predict_proba(self, X): pass

        model = DummyModel()
        df = pd.DataFrame({"col1": [1, 2], "col2": [3, 4]})
        model.validate_input(df)  # Should not raise

    def test_validate_input_empty(self):
        """Test input validation with empty DataFrame."""
        class DummyModel(BaseModel):
            def load(self, path): pass
            def predict(self, X): pass
            def predict_proba(self, X): pass

        model = DummyModel()
        df = pd.DataFrame()
        with pytest.raises(ValueError, match="empty"):
            model.validate_input(df)

    def test_validate_input_all_nan(self):
        """Test input validation with all NaN DataFrame."""
        class DummyModel(BaseModel):
            def load(self, path): pass
            def predict(self, X): pass
            def predict_proba(self, X): pass

        model = DummyModel()
        df = pd.DataFrame({"col1": [np.nan, np.nan]})
        with pytest.raises(ValueError, match="only NaN"):
            model.validate_input(df)


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
class TestSklearnModel:
    """Test SklearnModel class."""

    def create_test_model(self, tmp_path):
        """Create a test RandomForest model."""
        X = pd.DataFrame({"feat1": [0, 1, 0, 1], "feat2": [1, 1, 0, 0]})
        y = np.array([0, 1, 0, 1])
        model = RandomForestClassifier(n_estimators=2, random_state=42)
        model.fit(X, y)
        model_path = tmp_path / "test_model.pkl"
        joblib.dump(model, model_path)
        return model_path, X

    def test_load_model(self, tmp_path):
        """Test loading sklearn model."""
        model_path, _ = self.create_test_model(tmp_path)
        sk_model = SklearnModel()
        sk_model.load(model_path)

        assert sk_model.model is not None
        assert sk_model.metadata["type"] == "RandomForestClassifier"

    def test_load_nonexistent_model(self):
        """Test loading non-existent model file."""
        sk_model = SklearnModel()
        with pytest.raises(ModelLoadError, match="not found"):
            sk_model.load("nonexistent.pkl")

    def test_predict(self, tmp_path):
        """Test making predictions."""
        model_path, X = self.create_test_model(tmp_path)
        sk_model = SklearnModel()
        sk_model.load(model_path)

        predictions = sk_model.predict(X)
        assert len(predictions) == len(X)
        assert all(p in [0, 1] for p in predictions)

    def test_predict_proba(self, tmp_path):
        """Test getting prediction probabilities."""
        model_path, X = self.create_test_model(tmp_path)
        sk_model = SklearnModel()
        sk_model.load(model_path)

        proba = sk_model.predict_proba(X)
        assert len(proba) == len(X)
        assert all(0 <= p <= 1 for p in proba)

    def test_predict_without_load(self):
        """Test predicting without loading model."""
        sk_model = SklearnModel()
        X = pd.DataFrame({"col1": [1, 2]})
        with pytest.raises(PredictionError, match="Model not loaded"):
            sk_model.predict(X)

    def test_predict_proba_decision_function(self, tmp_path):
        """Test predict_proba with model having decision_function."""
        # Create a LogisticRegression model (has decision_function)
        X = pd.DataFrame({"feat1": [0, 1, 0, 1], "feat2": [1, 1, 0, 0]})
        y = np.array([0, 1, 0, 1])
        model = LogisticRegression(random_state=42)
        model.fit(X, y)
        model_path = tmp_path / "logistic.pkl"
        joblib.dump(model, model_path)

        sk_model = SklearnModel()
        sk_model.load(model_path)
        proba = sk_model.predict_proba(X)

        assert len(proba) == len(X)
        assert all(0 <= p <= 1 for p in proba)


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not available")
class TestTorchModel:
    """Test TorchModel class."""

    def create_test_model(self, tmp_path):
        """Create a test PyTorch model."""
        class SimpleNet(nn.Module):
            def __init__(self, input_dim):
                super().__init__()
                self.fc = nn.Linear(input_dim, 1)
                self.sigmoid = nn.Sigmoid()

            def forward(self, x):
                return self.sigmoid(self.fc(x))

        model = SimpleNet(2)
        model_path = tmp_path / "test_model.pt"
        torch.save(model.state_dict(), model_path)
        return model_path, SimpleNet

    def test_load_model(self, tmp_path):
        """Test loading PyTorch model."""
        model_path, model_builder = self.create_test_model(tmp_path)
        torch_model = TorchModel(model_builder=model_builder)
        torch_model.load(model_path, input_dim=2)

        assert torch_model.model is not None
        assert torch_model.input_dim == 2
        assert torch_model.metadata["type"] == "PyTorch"

    def test_load_without_builder(self, tmp_path):
        """Test loading without model builder."""
        model_path, _ = self.create_test_model(tmp_path)
        torch_model = TorchModel()
        with pytest.raises(ModelLoadError, match="Model builder"):
            torch_model.load(model_path)

    def test_predict(self, tmp_path):
        """Test making predictions."""
        model_path, model_builder = self.create_test_model(tmp_path)
        torch_model = TorchModel(model_builder=model_builder)
        torch_model.load(model_path, input_dim=2)

        X = pd.DataFrame({"feat1": [0.0, 1.0], "feat2": [1.0, 0.0]})
        predictions = torch_model.predict(X)

        assert len(predictions) == len(X)
        assert all(0 <= p <= 1 for p in predictions)  # Sigmoid output

    def test_predict_proba(self, tmp_path):
        """Test getting prediction probabilities."""
        model_path, model_builder = self.create_test_model(tmp_path)
        torch_model = TorchModel(model_builder=model_builder)
        torch_model.load(model_path, input_dim=2)

        X = pd.DataFrame({"feat1": [0.0, 1.0], "feat2": [1.0, 0.0]})
        proba = torch_model.predict_proba(X)

        assert len(proba) == len(X)
        assert all(0 <= p <= 1 for p in proba)

    def test_predict_batch_processing(self, tmp_path):
        """Test batch processing in predictions."""
        model_path, model_builder = self.create_test_model(tmp_path)
        torch_model = TorchModel(model_builder=model_builder)
        torch_model.load(model_path, input_dim=2)

        # Create data larger than batch size
        X = pd.DataFrame({"feat1": np.random.randn(2000), "feat2": np.random.randn(2000)})
        predictions = torch_model.predict(X, batch_size=500)

        assert len(predictions) == len(X)


class TestModelEnsemble:
    """Test ModelEnsemble class."""

    def create_mock_models(self):
        """Create mock models for testing."""
        models = []
        for i in range(3):
            model = Mock(spec=BaseModel)
            model.predict.return_value = np.array([0, 1, 0, 1])
            model.predict_proba.return_value = np.array([0.2, 0.8, 0.3, 0.7])
            models.append(model)
        return models

    def test_ensemble_soft_voting(self):
        """Test ensemble with soft voting."""
        models = self.create_mock_models()
        ensemble = ModelEnsemble(models, voting="soft")

        X = pd.DataFrame({"col1": [1, 2, 3, 4]})
        proba = ensemble.predict_proba(X)

        assert len(proba) == 4
        assert all(0 <= p <= 1 for p in proba)

    def test_ensemble_hard_voting(self):
        """Test ensemble with hard voting."""
        models = self.create_mock_models()
        ensemble = ModelEnsemble(models, voting="hard")

        X = pd.DataFrame({"col1": [1, 2, 3, 4]})
        predictions = ensemble.predict(X)

        assert len(predictions) == 4
        assert all(p in [0, 1] for p in predictions)

    def test_ensemble_weighted_voting(self):
        """Test ensemble with weighted voting."""
        models = self.create_mock_models()
        # Give more weight to first model
        weights = [0.5, 0.25, 0.25]
        ensemble = ModelEnsemble(models, weights=weights, voting="soft")

        X = pd.DataFrame({"col1": [1, 2, 3, 4]})
        proba = ensemble.predict_proba(X)

        assert len(proba) == 4
        # Weights should be normalized
        assert sum(ensemble.weights) == 1.0

    def test_ensemble_mismatched_weights(self):
        """Test ensemble with mismatched weights."""
        models = self.create_mock_models()
        weights = [0.5, 0.5]  # Only 2 weights for 3 models
        with pytest.raises(ValueError, match="must match"):
            ModelEnsemble(models, weights=weights)


class TestLegacyFunctions:
    """Test legacy compatibility functions."""

    @pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
    def test_predict_sklearn_raw_model(self):
        """Test predict_sklearn with raw sklearn model."""
        X = pd.DataFrame({"feat1": [0, 1, 0, 1], "feat2": [1, 1, 0, 0]})
        y = np.array([0, 1, 0, 1])
        model = RandomForestClassifier(n_estimators=2, random_state=42)
        model.fit(X, y)

        proba = predict_sklearn(model, X)
        assert len(proba) == len(X)
        assert all(0 <= p <= 1 for p in proba)

    @pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
    def test_load_sklearn_model(self, tmp_path):
        """Test load_sklearn_model convenience function."""
        X = pd.DataFrame({"feat1": [0, 1], "feat2": [1, 0]})
        y = np.array([0, 1])
        model = RandomForestClassifier(n_estimators=2, random_state=42)
        model.fit(X, y)
        model_path = tmp_path / "model.pkl"
        joblib.dump(model, model_path)

        loaded = load_sklearn_model(model_path)
        assert isinstance(loaded, SklearnModel)
        assert loaded.model is not None

    def test_align_features(self, tmp_path):
        """Test align_features function."""
        from back_end_1_0.preprocess import FeatureAligner

        aligner = FeatureAligner(feature_names=["col1", "col2"])
        aligner_path = tmp_path / "aligner.pkl"
        aligner.save(aligner_path)

        df = pd.DataFrame({"col1": [1, 2], "col2": [3, 4], "col3": [5, 6]})
        aligned = align_features(df, aligner_path)

        assert list(aligned.columns) == ["col1", "col2"]

    def test_align_features_no_aligner(self):
        """Test align_features without aligner."""
        df = pd.DataFrame({"col1": [1, 2]})
        result = align_features(df, None)
        pd.testing.assert_frame_equal(result, df)


class TestModelRegistry:
    """Test model registry creation."""

    def test_create_model_registry(self):
        """Test creating model registry."""
        registry = create_model_registry()

        if SKLEARN_AVAILABLE:
            assert "sklearn" in registry
            assert "rf" in registry
            assert "xgb" in registry
            assert registry["sklearn"] == SklearnModel

        if TORCH_AVAILABLE:
            assert "torch" in registry
            assert "pytorch" in registry
            assert "nn" in registry
            assert registry["torch"] == TorchModel

        # If neither is available, registry should be empty
        if not SKLEARN_AVAILABLE and not TORCH_AVAILABLE:
            assert len(registry) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])