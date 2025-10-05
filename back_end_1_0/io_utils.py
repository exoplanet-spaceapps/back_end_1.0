"""Input/Output utilities for handling CSV and ZIP file operations."""

from __future__ import annotations
import io
import zipfile
from typing import List, Optional, Union, BinaryIO
from pathlib import Path
import numpy as np
import pandas as pd
from .logger import get_logger
from .config import get_config

logger = get_logger(__name__)


class DataReadError(Exception):
    """Exception raised when data reading fails."""
    pass


def read_csv_bytes(
    file_bytes: bytes,
    filename: str,
    encoding: str = 'utf-8',
    **kwargs
) -> pd.DataFrame:
    """
    Read a single CSV file from raw bytes.

    Args:
        file_bytes: Raw bytes of the CSV file
        filename: Name of the file (for logging)
        encoding: Text encoding to use
        **kwargs: Additional arguments to pass to pd.read_csv

    Returns:
        DataFrame containing the CSV data

    Raises:
        DataReadError: If the CSV cannot be read
    """
    logger.info(f"Reading CSV file: {filename}")
    try:
        bio = io.BytesIO(file_bytes)
        df = pd.read_csv(bio, encoding=encoding, **kwargs)

        # Validate that we got a valid CSV structure
        # If pandas read a single column with the input text as column name, it's likely not a real CSV
        if len(df.columns) == 1 and df.columns[0] == 'not a csv':
            raise DataReadError(f"Invalid CSV format in {filename}")

        logger.info(f"Successfully read CSV: {filename} - Shape: {df.shape}")
        return df
    except DataReadError:
        raise
    except Exception as e:
        logger.error(f"Failed to read CSV {filename}: {e}")
        raise DataReadError(f"Failed to read CSV {filename}: {str(e)}")


def read_csv_folder_from_zip(
    zip_bytes: bytes,
    inner_ext: str = ".csv",
    encoding: str = 'utf-8',
    concat_axis: int = 0,
    **kwargs
) -> pd.DataFrame:
    """
    Combine all CSV files from a ZIP archive into a single DataFrame.

    Args:
        zip_bytes: Raw bytes of the ZIP file
        inner_ext: File extension to look for in the ZIP
        encoding: Text encoding to use
        concat_axis: Axis along which to concatenate (0 for rows, 1 for columns)
        **kwargs: Additional arguments to pass to pd.read_csv

    Returns:
        Concatenated DataFrame from all CSV files in the ZIP

    Raises:
        DataReadError: If the ZIP cannot be read or contains no valid files
    """
    logger.info(f"Reading CSV files from ZIP archive")
    try:
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    except Exception as e:
        logger.error(f"Failed to open ZIP file: {e}")
        raise DataReadError(f"Failed to open ZIP file: {str(e)}")

    frames = []
    files_processed = []

    for name in zf.namelist():
        if name.lower().endswith(inner_ext) and not name.startswith("__MACOSX"):
            logger.debug(f"Processing file from ZIP: {name}")
            try:
                with zf.open(name) as fh:
                    df = pd.read_csv(fh, encoding=encoding, **kwargs)
                    frames.append(df)
                    files_processed.append(name)
                    logger.debug(f"Read {name}: Shape {df.shape}")
            except Exception as e:
                logger.warning(f"Failed to read {name} from ZIP: {e}")
                continue

    if not frames:
        logger.error(f"No {inner_ext} files found in the uploaded ZIP")
        raise DataReadError(f"No {inner_ext} files found in the uploaded ZIP")

    logger.info(f"Concatenating {len(frames)} files from ZIP")
    df = pd.concat(frames, axis=concat_axis, ignore_index=True)

    if concat_axis == 0:
        df = df.sort_index()

    logger.info(f"Successfully processed ZIP - Final shape: {df.shape}, Files: {files_processed}")
    return df


def drop_index_artifacts(df: pd.DataFrame, inplace: bool = False) -> pd.DataFrame:
    """
    Remove common index artifacts from DataFrame.

    Args:
        df: Input DataFrame
        inplace: Whether to modify the DataFrame in place

    Returns:
        Cleaned DataFrame
    """
    if not inplace:
        df = df.copy()

    artifacts = ['Unnamed: 0', 'index', '__index']
    dropped = []

    for col in artifacts:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)
            dropped.append(col)

    if dropped:
        logger.debug(f"Dropped index artifacts: {dropped}")

    return df


def basic_clean(
    df: pd.DataFrame,
    fill_value: Optional[float] = None,
    drop_inf: bool = True,
    drop_nan_rows: bool = False,
    inplace: bool = False
) -> pd.DataFrame:
    """
    Perform basic cleaning operations on DataFrame.

    Args:
        df: Input DataFrame
        fill_value: Value to use for filling NaN values (default from config)
        drop_inf: Whether to replace infinite values with NaN
        drop_nan_rows: Whether to drop rows with NaN values
        inplace: Whether to modify the DataFrame in place

    Returns:
        Cleaned DataFrame
    """
    config = get_config()
    if fill_value is None:
        fill_value = config.data.fill_value

    if not inplace:
        df = df.copy()

    initial_shape = df.shape
    logger.debug(f"Starting basic_clean - Initial shape: {initial_shape}")

    # Handle infinite values
    if drop_inf:
        inf_count = np.isinf(df.select_dtypes(include=[np.number]).values).sum()
        if inf_count > 0:
            df.replace([np.inf, -np.inf], np.nan, inplace=True)
            logger.debug(f"Replaced {inf_count} infinite values with NaN")

    # Handle NaN values
    nan_count = df.isna().sum().sum()
    if nan_count > 0:
        if drop_nan_rows:
            df.dropna(inplace=True)
            logger.debug(f"Dropped rows with NaN values - New shape: {df.shape}")
        else:
            df.fillna(fill_value, inplace=True)
            logger.debug(f"Filled {nan_count} NaN values with {fill_value}")

    logger.debug(f"Completed basic_clean - Final shape: {df.shape}")
    return df


def drop_constant_and_allnan(
    df: pd.DataFrame,
    inplace: bool = False
) -> pd.DataFrame:
    """
    Drop columns that have constant values or are all NaN.

    Args:
        df: Input DataFrame
        inplace: Whether to modify the DataFrame in place

    Returns:
        DataFrame with constant and all-NaN columns removed
    """
    if not inplace:
        df = df.copy()

    initial_cols = len(df.columns)

    # Find columns with only one unique value (constant)
    nunique = df.nunique(dropna=True)
    constant_cols = [c for c in df.columns if nunique.get(c, 2) <= 1]

    # Find columns that are all NaN
    nan_cols = df.columns[df.isna().all()].tolist()

    # Combine and drop
    columns_to_drop = sorted(set(constant_cols + nan_cols))

    if columns_to_drop:
        df.drop(columns=columns_to_drop, inplace=True)
        logger.info(
            f"Dropped {len(columns_to_drop)} columns "
            f"({len(constant_cols)} constant, {len(nan_cols)} all-NaN)"
        )
        logger.debug(f"Dropped columns: {columns_to_drop}")

    final_cols = len(df.columns)
    logger.debug(f"Column count: {initial_cols} -> {final_cols}")

    return df


def validate_dataframe(
    df: pd.DataFrame,
    min_rows: int = 1,
    min_cols: int = 1,
    required_cols: Optional[List[str]] = None,
    max_rows: Optional[int] = None
) -> None:
    """
    Validate a DataFrame meets basic requirements.

    Args:
        df: DataFrame to validate
        min_rows: Minimum number of rows required
        min_cols: Minimum number of columns required
        required_cols: List of column names that must be present
        max_rows: Maximum number of rows allowed

    Raises:
        ValueError: If validation fails
    """
    # Check shape
    if len(df) == 0 and len(df.columns) == 0:
        raise ValueError("DataFrame is empty")
    if len(df) < min_rows:
        raise ValueError(f"DataFrame has {len(df)} rows, minimum {min_rows} required")

    if len(df.columns) < min_cols:
        raise ValueError(f"DataFrame has {len(df.columns)} columns, minimum {min_cols} required")

    if max_rows and len(df) > max_rows:
        raise ValueError(f"DataFrame has {len(df)} rows, maximum {max_rows} allowed")

    # Check required columns
    if required_cols:
        missing = set(required_cols) - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    # Check for completely empty DataFrame
    if df.empty:
        raise ValueError("DataFrame is empty")

    # Check for all NaN
    if df.isna().all().all():
        raise ValueError("DataFrame contains only NaN values")

    logger.debug(f"DataFrame validation passed - Shape: {df.shape}")


def save_dataframe(
    df: pd.DataFrame,
    path: Union[str, Path],
    format: str = "csv",
    **kwargs
) -> None:
    """
    Save DataFrame to file.

    Args:
        df: DataFrame to save
        path: Output file path
        format: Output format ('csv', 'parquet', 'excel', 'json')
        **kwargs: Additional arguments for the save method

    Raises:
        ValueError: If format is not supported
        IOError: If save fails
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    format = format.lower()
    logger.info(f"Saving DataFrame to {path} as {format}")

    try:
        if format == "csv":
            df.to_csv(path, **kwargs)
        elif format == "parquet":
            df.to_parquet(path, **kwargs)
        elif format == "excel":
            df.to_excel(path, **kwargs)
        elif format == "json":
            df.to_json(path, **kwargs)
        else:
            raise ValueError(f"Unsupported format: {format}")

        logger.info(f"Successfully saved DataFrame to {path}")
    except ValueError:
        raise
    except Exception as e:
        logger.error(f"Failed to save DataFrame to {path}: {e}")
        raise IOError(f"Failed to save DataFrame: {str(e)}")


def load_dataframe(
    path: Union[str, Path],
    format: Optional[str] = None,
    **kwargs
) -> pd.DataFrame:
    """
    Load DataFrame from file.

    Args:
        path: Input file path
        format: Input format (auto-detected if None)
        **kwargs: Additional arguments for the read method

    Returns:
        Loaded DataFrame

    Raises:
        ValueError: If format is not supported
        IOError: If load fails
    """
    path = Path(path)

    if not path.exists():
        raise IOError(f"File not found: {path}")

    # Auto-detect format from extension
    if format is None:
        ext = path.suffix.lower()
        format_map = {
            '.csv': 'csv',
            '.parquet': 'parquet',
            '.xlsx': 'excel',
            '.xls': 'excel',
            '.json': 'json'
        }
        format = format_map.get(ext)
        if not format:
            raise ValueError(f"Cannot auto-detect format for extension: {ext}")

    format = format.lower()
    logger.info(f"Loading DataFrame from {path} as {format}")

    try:
        if format == "csv":
            df = pd.read_csv(path, **kwargs)
        elif format == "parquet":
            df = pd.read_parquet(path, **kwargs)
        elif format == "excel":
            df = pd.read_excel(path, **kwargs)
        elif format == "json":
            df = pd.read_json(path, **kwargs)
        else:
            raise ValueError(f"Unsupported format: {format}")

        logger.info(f"Successfully loaded DataFrame from {path} - Shape: {df.shape}")
        return df
    except Exception as e:
        logger.error(f"Failed to load DataFrame from {path}: {e}")
        raise IOError(f"Failed to load DataFrame: {str(e)}")