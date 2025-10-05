"""Unit tests for preprocess module."""

import pytest
import numpy as np
import pandas as pd
import tempfile
from pathlib import Path
import sys
import os
import json

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from back_end_1_0.preprocess import (
    FeatureAligner,
    split_label,
    Scaler,
    create_feature_pipeline
)


class TestFeatureAligner:
    """Test FeatureAligner class."""

    def test_init(self):
        """Test FeatureAligner initialization."""
        aligner = FeatureAligner(feature_names=["col1", "col2"])
        assert aligner.feature_names == ["col1", "col2"]
        assert aligner.fill_value == 0.0

    def test_init_empty_features(self):
        """Test initialization with empty features."""
        with pytest.raises(ValueError, match="cannot be empty"):
            FeatureAligner(feature_names=[])

    def test_init_duplicate_features(self):
        """Test initialization with duplicate features."""
        with pytest.raises(ValueError, match="contains duplicates"):
            FeatureAligner(feature_names=["col1", "col1"])

    def test_transform_matching_columns(self):
        """Test transform with matching columns."""
        aligner = FeatureAligner(feature_names=["col1", "col2"])
        df = pd.DataFrame({"col1": [1, 2], "col2": [3, 4]})
        result = aligner.transform(df)
        pd.testing.assert_frame_equal(result, df)

    def test_transform_missing_columns(self):
        """Test transform with missing columns."""
        aligner = FeatureAligner(feature_names=["col1", "col2", "col3"])
        df = pd.DataFrame({"col1": [1, 2], "col2": [3, 4]})
        result = aligner.transform(df)

        assert list(result.columns) == ["col1", "col2", "col3"]
        assert result["col3"].tolist() == [0.0, 0.0]

    def test_transform_extra_columns(self):
        """Test transform with extra columns."""
        aligner = FeatureAligner(feature_names=["col1", "col2"])
        df = pd.DataFrame({"col1": [1, 2], "col2": [3, 4], "col3": [5, 6]})
        result = aligner.transform(df)

        assert list(result.columns) == ["col1", "col2"]
        assert "col3" not in result.columns

    def test_transform_reorder(self):
        """Test transform reorders columns."""
        aligner = FeatureAligner(feature_names=["col2", "col1"])
        df = pd.DataFrame({"col1": [1, 2], "col2": [3, 4]})
        result = aligner.transform(df)

        assert list(result.columns) == ["col2", "col1"]
        assert result["col2"].tolist() == [3, 4]
        assert result["col1"].tolist() == [1, 2]

    def test_transform_empty_dataframe(self):
        """Test transform with empty DataFrame."""
        aligner = FeatureAligner(feature_names=["col1"])
        df = pd.DataFrame()
        with pytest.raises(ValueError, match="empty DataFrame"):
            aligner.transform(df)

    def test_fit_transform(self):
        """Test fit_transform method."""
        aligner = FeatureAligner(feature_names=["dummy"])
        df = pd.DataFrame({"col1": [1, 2], "col2": [3, 4]})
        result = aligner.fit_transform(df)

        assert aligner.feature_names == ["col1", "col2"]
        pd.testing.assert_frame_equal(result, df)

    def test_get_feature_info(self):
        """Test get_feature_info method."""
        aligner = FeatureAligner(
            feature_names=["col1", "col2"],
            fill_value=1.0,
            metadata={"version": "1.0"}
        )
        info = aligner.get_feature_info()

        assert info["n_features"] == 2
        assert info["fill_value"] == 1.0
        assert info["metadata"]["version"] == "1.0"

    def test_save_load_joblib(self, tmp_path):
        """Test saving and loading with joblib."""
        aligner = FeatureAligner(feature_names=["col1", "col2"], fill_value=1.0)
        file_path = tmp_path / "aligner.pkl"

        aligner.save(file_path, format="joblib")
        loaded = FeatureAligner.load(file_path, format="joblib")

        assert loaded.feature_names == aligner.feature_names
        assert loaded.fill_value == aligner.fill_value

    def test_save_load_json(self, tmp_path):
        """Test saving and loading with JSON."""
        aligner = FeatureAligner(feature_names=["col1", "col2"], fill_value=1.0)
        file_path = tmp_path / "aligner.json"

        aligner.save(file_path, format="json")
        loaded = FeatureAligner.load(file_path, format="json")

        assert loaded.feature_names == aligner.feature_names
        assert loaded.fill_value == aligner.fill_value

    def test_load_auto_detect_format(self, tmp_path):
        """Test auto-detecting format on load."""
        aligner = FeatureAligner(feature_names=["col1", "col2"])
        json_path = tmp_path / "aligner.json"

        aligner.save(json_path, format="json")
        loaded = FeatureAligner.load(json_path)  # Should auto-detect JSON

        assert loaded.feature_names == aligner.feature_names

    def test_save_invalid_format(self, tmp_path):
        """Test saving with invalid format."""
        aligner = FeatureAligner(feature_names=["col1"])
        with pytest.raises(ValueError, match="Unsupported format"):
            aligner.save(tmp_path / "test.txt", format="invalid")

    def test_load_nonexistent_file(self):
        """Test loading non-existent file."""
        with pytest.raises(IOError, match="File not found"):
            FeatureAligner.load("nonexistent.pkl")


class TestSplitLabel:
    """Test split_label function."""

    def test_split_with_label(self):
        """Test splitting with label column."""
        df = pd.DataFrame({
            "feature1": [1, 2, 3],
            "feature2": [4, 5, 6],
            "label": [0, 1, 0]
        })
        X, y = split_label(df, label_col="label")

        assert list(X.columns) == ["feature1", "feature2"]
        assert y.name == "label"
        assert len(X) == len(y) == 3

    def test_split_no_label(self):
        """Test splitting without label column."""
        df = pd.DataFrame({"col1": [1, 2], "col2": [3, 4]})
        X, y = split_label(df, label_col=None)

        pd.testing.assert_frame_equal(X, df)
        assert y is None

    def test_split_missing_label(self):
        """Test splitting with missing label column."""
        df = pd.DataFrame({"col1": [1, 2], "col2": [3, 4]})
        with pytest.raises(ValueError, match="not found"):
            split_label(df, label_col="missing")

    def test_split_empty_features(self):
        """Test splitting results in empty features."""
        df = pd.DataFrame({"label": [0, 1]})
        with pytest.raises(ValueError, match="empty after removing label"):
            split_label(df, label_col="label", validate=True)

    def test_split_all_nan_labels(self):
        """Test splitting with all NaN labels."""
        df = pd.DataFrame({
            "feature": [1, 2],
            "label": [np.nan, np.nan]
        })
        # Should log warning but not raise
        X, y = split_label(df, label_col="label")
        assert y.isna().all()


class TestScaler:
    """Test Scaler class."""

    def test_standard_scaler(self):
        """Test standard scaling."""
        scaler = Scaler(method="standard")
        df = pd.DataFrame({"col1": [1, 2, 3], "col2": [4, 5, 6]})

        scaled = scaler.fit_transform(df)

        # Check mean is approximately 0
        assert np.allclose(scaled.mean(), 0, atol=1e-10)
        # Check std is approximately 1
        assert np.allclose(scaled.std(), 1, atol=1e-10)

    def test_minmax_scaler(self):
        """Test min-max scaling."""
        scaler = Scaler(method="minmax")
        df = pd.DataFrame({"col1": [1, 2, 3], "col2": [4, 8, 12]})

        scaled = scaler.fit_transform(df)

        # Check min is 0 and max is 1
        assert np.allclose(scaled.min(), 0)
        assert np.allclose(scaled.max(), 1)

    def test_robust_scaler(self):
        """Test robust scaling."""
        scaler = Scaler(method="robust")
        df = pd.DataFrame({"col1": [1, 2, 3, 100], "col2": [4, 5, 6, 200]})

        scaled = scaler.fit_transform(df)

        # Robust scaler should be less affected by outliers
        assert scaled.shape == df.shape

    def test_clip_range(self):
        """Test clipping after scaling."""
        scaler = Scaler(method="standard", clip_range=(-1, 1))
        df = pd.DataFrame({"col1": [1, 5, 10]})

        scaled = scaler.fit_transform(df)

        assert scaled.min().min() >= -1
        assert scaled.max().max() <= 1

    def test_inverse_transform(self):
        """Test inverse transformation."""
        scaler = Scaler(method="standard")
        df = pd.DataFrame({"col1": [1, 2, 3], "col2": [4, 5, 6]})

        scaled = scaler.fit_transform(df)
        restored = scaler.inverse_transform(scaled)

        pd.testing.assert_frame_equal(df, restored, atol=1e-10)

    def test_transform_without_fit(self):
        """Test transform without fitting."""
        scaler = Scaler(method="standard")
        df = pd.DataFrame({"col1": [1, 2, 3]})

        with pytest.raises(ValueError, match="must be fitted"):
            scaler.transform(df)

    def test_invalid_method(self):
        """Test invalid scaling method."""
        scaler = Scaler(method="invalid")
        df = pd.DataFrame({"col1": [1, 2, 3]})

        with pytest.raises(ValueError, match="Unknown scaling method"):
            scaler.fit(df)

    def test_save_load(self, tmp_path):
        """Test saving and loading scaler."""
        scaler = Scaler(method="standard")
        df = pd.DataFrame({"col1": [1, 2, 3], "col2": [4, 5, 6]})
        scaler.fit(df)

        file_path = tmp_path / "scaler.pkl"
        scaler.save(file_path)

        loaded = Scaler.load(file_path)
        assert loaded.method == scaler.method
        assert loaded.fitted == True

        # Test that loaded scaler works
        scaled = loaded.transform(df)
        assert np.allclose(scaled.mean(), 0, atol=1e-10)


class TestCreateFeaturePipeline:
    """Test create_feature_pipeline function."""

    def test_pipeline_with_aligner(self):
        """Test pipeline with FeatureAligner."""
        aligner = FeatureAligner(feature_names=["col1", "col2"])
        pipeline = create_feature_pipeline(aligner=aligner)

        df = pd.DataFrame({"col1": [1, 2], "col2": [3, 4], "col3": [5, 6]})
        result = pipeline(df)

        assert list(result.columns) == ["col1", "col2"]

    def test_pipeline_with_scaler(self):
        """Test pipeline with Scaler."""
        scaler = Scaler(method="standard")
        df_train = pd.DataFrame({"col1": [1, 2, 3], "col2": [4, 5, 6]})
        scaler.fit(df_train)

        pipeline = create_feature_pipeline(scaler=scaler)

        df = pd.DataFrame({"col1": [2, 3], "col2": [5, 6]})
        result = pipeline(df)

        # Check that scaling was applied
        assert abs(result.mean().mean()) < 1  # Mean should be close to 0

    def test_pipeline_with_drop_constant(self):
        """Test pipeline with drop_constant."""
        pipeline = create_feature_pipeline(drop_constant=True)

        df = pd.DataFrame({
            "constant": [1, 1, 1],
            "variable": [1, 2, 3]
        })
        result = pipeline(df)

        assert "constant" not in result.columns
        assert "variable" in result.columns

    def test_pipeline_combined(self):
        """Test pipeline with multiple components."""
        aligner = FeatureAligner(feature_names=["variable"])
        scaler = Scaler(method="minmax")
        scaler.fit(pd.DataFrame({"variable": [1, 2, 3]}))

        pipeline = create_feature_pipeline(
            aligner=aligner,
            scaler=scaler,
            drop_constant=True
        )

        df = pd.DataFrame({
            "constant": [1, 1],
            "variable": [1, 3],
            "extra": [4, 5]
        })
        result = pipeline(df)

        # Should only have "variable" column, scaled
        assert list(result.columns) == ["variable"]
        assert result.min().min() >= 0
        assert result.max().max() <= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])