"""Data preprocessing utilities for feature alignment and transformation."""

from __future__ import annotations
from dataclasses import dataclass, asdict, field
from typing import Optional, List, Tuple, Dict, Any, Union
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import json
from .logger import get_logger

logger = get_logger(__name__)


@dataclass
class FeatureAligner:
    """
    Ensure incoming DataFrame has the same columns (order + presence) used at training time.

    This class handles:
    - Dropping unknown columns not seen during training
    - Adding missing columns with a specified fill value
    - Reordering columns to match training order
    """

    feature_names: List[str]
    fill_value: float = 0.0
    drop_unknown: bool = True
    verbose: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Validate initial configuration."""
        if not self.feature_names:
            raise ValueError("feature_names cannot be empty")
        if len(self.feature_names) != len(set(self.feature_names)):
            raise ValueError("feature_names contains duplicates")

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform DataFrame to match training features.

        Args:
            df: Input DataFrame to align

        Returns:
            Aligned DataFrame with same columns as training

        Raises:
            ValueError: If transformation fails
        """
        if df.empty:
            raise ValueError("Cannot transform empty DataFrame")

        logger.debug(f"Aligning features - Input shape: {df.shape}")

        # Identify column differences
        input_cols = set(df.columns)
        expected_cols = set(self.feature_names)

        known_cols = list(expected_cols & input_cols)
        unknown_cols = list(input_cols - expected_cols)
        missing_cols = list(expected_cols - input_cols)

        if self.verbose and (unknown_cols or missing_cols):
            logger.info(f"Feature alignment: {len(unknown_cols)} unknown, {len(missing_cols)} missing")
            if unknown_cols:
                logger.debug(f"Unknown columns (will be dropped): {unknown_cols[:10]}...")
            if missing_cols:
                logger.debug(f"Missing columns (will be filled): {missing_cols[:10]}...")

        # Start with known columns
        result = df[known_cols].copy()

        # Add missing columns with fill value
        for col in missing_cols:
            result[col] = self.fill_value

        # Reorder to match training order
        result = result[self.feature_names]

        logger.debug(f"Feature alignment complete - Output shape: {result.shape}")
        return result

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit the aligner to a DataFrame and transform it.

        This is mainly used during training to establish the feature names.

        Args:
            df: DataFrame to fit and transform

        Returns:
            Original DataFrame (no transformation during fit)
        """
        self.feature_names = df.columns.tolist()
        logger.info(f"Fitted FeatureAligner with {len(self.feature_names)} features")
        return df

    def get_feature_info(self) -> Dict[str, Any]:
        """
        Get information about the features.

        Returns:
            Dictionary containing feature statistics
        """
        return {
            "n_features": len(self.feature_names),
            "fill_value": self.fill_value,
            "drop_unknown": self.drop_unknown,
            "features": self.feature_names[:20],  # First 20 for display
            "metadata": self.metadata
        }

    def save(self, path: Union[str, Path], format: str = "joblib") -> None:
        """
        Save the aligner to a file.

        Args:
            path: Output file path
            format: Save format ('joblib' or 'json')

        Raises:
            ValueError: If format is not supported
            IOError: If save fails
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = asdict(self)
        logger.info(f"Saving FeatureAligner to {path} as {format}")

        try:
            if format == "joblib":
                joblib.dump(data, path)
            elif format == "json":
                with open(path, 'w') as f:
                    json.dump(data, f, indent=2)
            else:
                raise ValueError(f"Unsupported format: {format}")
            logger.info(f"Successfully saved FeatureAligner to {path}")
        except ValueError:
            raise
        except Exception as e:
            logger.error(f"Failed to save FeatureAligner: {e}")
            raise IOError(f"Failed to save FeatureAligner: {str(e)}")

    @staticmethod
    def load(path: Union[str, Path], format: Optional[str] = None) -> FeatureAligner:
        """
        Load an aligner from a file.

        Args:
            path: Input file path
            format: Load format (auto-detected if None)

        Returns:
            Loaded FeatureAligner instance

        Raises:
            ValueError: If format is not supported
            IOError: If load fails
        """
        path = Path(path)

        if not path.exists():
            raise IOError(f"File not found: {path}")

        # Auto-detect format
        if format is None:
            format = "json" if path.suffix == ".json" else "joblib"

        logger.info(f"Loading FeatureAligner from {path} as {format}")

        try:
            if format == "joblib":
                data = joblib.load(path)
            elif format == "json":
                with open(path, 'r') as f:
                    data = json.load(f)
            else:
                raise ValueError(f"Unsupported format: {format}")

            aligner = FeatureAligner(**data)
            logger.info(f"Successfully loaded FeatureAligner with {len(aligner.feature_names)} features")
            return aligner
        except Exception as e:
            logger.error(f"Failed to load FeatureAligner: {e}")
            raise IOError(f"Failed to load FeatureAligner: {str(e)}")


def split_label(
    df: pd.DataFrame,
    label_col: Optional[str] = None,
    validate: bool = True
) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    """
    Split DataFrame into features and labels.

    Args:
        df: Input DataFrame
        label_col: Name of the label column
        validate: Whether to validate the split

    Returns:
        Tuple of (features DataFrame, labels Series or None)

    Raises:
        ValueError: If label column is specified but not found
    """
    if label_col:
        if label_col not in df.columns:
            raise ValueError(f"Label column '{label_col}' not found in DataFrame")

        y = df[label_col]
        X = df.drop(columns=[label_col])

        if validate:
            if X.empty:
                raise ValueError("Features DataFrame is empty after removing label")
            if y.isna().all():
                logger.warning("All label values are NaN")

        logger.debug(f"Split data - Features: {X.shape}, Labels: {y.shape}")
        return X, y

    return df.copy(), None


class Scaler:
    """
    Custom scaler for feature normalization.
    """

    def __init__(
        self,
        method: str = "standard",
        clip_range: Optional[Tuple[float, float]] = None
    ):
        """
        Initialize scaler.

        Args:
            method: Scaling method ('standard', 'minmax', 'robust')
            clip_range: Optional range to clip values after scaling
        """
        self.method = method
        self.clip_range = clip_range
        self.fitted = False
        self.params: Dict[str, Any] = {}

    def fit(self, X: pd.DataFrame) -> Scaler:
        """
        Fit the scaler to the data.

        Args:
            X: Training data

        Returns:
            Self for chaining
        """
        logger.debug(f"Fitting {self.method} scaler to shape {X.shape}")

        # Store original dtypes for inverse transform
        self.params["dtypes"] = X.dtypes.to_dict()

        if self.method == "standard":
            self.params["mean"] = X.mean()
            self.params["std"] = X.std().replace(0, 1)
        elif self.method == "minmax":
            self.params["min"] = X.min()
            self.params["max"] = X.max()
            self.params["range"] = self.params["max"] - self.params["min"]
            self.params["range"][self.params["range"] == 0] = 1
        elif self.method == "robust":
            self.params["median"] = X.median()
            self.params["mad"] = (X - self.params["median"]).abs().median()
            self.params["mad"][self.params["mad"] == 0] = 1
        else:
            raise ValueError(f"Unknown scaling method: {self.method}")

        self.fitted = True
        logger.info(f"Fitted {self.method} scaler")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data using fitted parameters.

        Args:
            X: Data to transform

        Returns:
            Scaled DataFrame

        Raises:
            ValueError: If scaler is not fitted
        """
        if not self.fitted:
            raise ValueError("Scaler must be fitted before transform")

        logger.debug(f"Transforming data with {self.method} scaler")

        if self.method == "standard":
            X_scaled = (X - self.params["mean"]) / self.params["std"]
        elif self.method == "minmax":
            X_scaled = (X - self.params["min"]) / self.params["range"]
        elif self.method == "robust":
            X_scaled = (X - self.params["median"]) / self.params["mad"]
        else:
            raise ValueError(f"Unknown scaling method: {self.method}")

        # Apply clipping if specified
        if self.clip_range:
            X_scaled = X_scaled.clip(lower=self.clip_range[0], upper=self.clip_range[1])

        return X_scaled

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Fit and transform in one step.

        Args:
            X: Data to fit and transform

        Returns:
            Scaled DataFrame
        """
        return self.fit(X).transform(X)

    def inverse_transform(self, X_scaled: pd.DataFrame) -> pd.DataFrame:
        """
        Reverse the scaling transformation.

        Args:
            X_scaled: Scaled data

        Returns:
            Original scale DataFrame

        Raises:
            ValueError: If scaler is not fitted
        """
        if not self.fitted:
            raise ValueError("Scaler must be fitted before inverse_transform")

        logger.debug(f"Inverse transforming data with {self.method} scaler")

        if self.method == "standard":
            X = X_scaled * self.params["std"] + self.params["mean"]
        elif self.method == "minmax":
            X = X_scaled * self.params["range"] + self.params["min"]
        elif self.method == "robust":
            X = X_scaled * self.params["mad"] + self.params["median"]
        else:
            raise ValueError(f"Unknown scaling method: {self.method}")

        # Restore original dtypes if available
        if "dtypes" in self.params:
            for col, dtype in self.params["dtypes"].items():
                if col in X.columns:
                    # Only convert to int types if values are close to integers
                    if 'int' in str(dtype):
                        if X[col].apply(lambda x: x == int(x) if pd.notna(x) else True).all():
                            X[col] = X[col].round().astype(dtype)
                    else:
                        X[col] = X[col].astype(dtype)

        return X

    def save(self, path: Union[str, Path]) -> None:
        """Save scaler to file."""
        data = {
            "method": self.method,
            "clip_range": self.clip_range,
            "fitted": self.fitted,
            "params": {k: v.to_dict() if hasattr(v, 'to_dict') else v
                      for k, v in self.params.items()}
        }
        joblib.dump(data, path)
        logger.info(f"Saved scaler to {path}")

    @staticmethod
    def load(path: Union[str, Path]) -> Scaler:
        """Load scaler from file."""
        data = joblib.load(path)
        scaler = Scaler(data["method"], data["clip_range"])
        scaler.fitted = data["fitted"]

        # Convert params back to pandas objects
        for k, v in data["params"].items():
            if isinstance(v, dict):
                scaler.params[k] = pd.Series(v)
            else:
                scaler.params[k] = v

        logger.info(f"Loaded scaler from {path}")
        return scaler


def create_feature_pipeline(
    aligner: Optional[FeatureAligner] = None,
    scaler: Optional[Scaler] = None,
    drop_constant: bool = False,
    drop_nan: bool = False
) -> callable:
    """
    Create a preprocessing pipeline function.

    Args:
        aligner: Optional FeatureAligner
        scaler: Optional Scaler
        drop_constant: Whether to drop constant columns
        drop_nan: Whether to drop NaN columns

    Returns:
        Pipeline function that transforms DataFrames
    """
    def pipeline(df: pd.DataFrame) -> pd.DataFrame:
        """Apply preprocessing pipeline."""
        result = df.copy()

        # Drop constant/NaN columns if requested
        if drop_constant or drop_nan:
            from .io_utils import drop_constant_and_allnan
            result = drop_constant_and_allnan(result)

        # Apply feature alignment
        if aligner:
            result = aligner.transform(result)

        # Apply scaling
        if scaler:
            result = scaler.transform(result)

        return result

    return pipeline