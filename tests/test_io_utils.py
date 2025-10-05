"""Unit tests for io_utils module."""

import pytest
import numpy as np
import pandas as pd
import io
import zipfile
import tempfile
from pathlib import Path
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from back_end_1_0.io_utils import (
    read_csv_bytes,
    read_csv_folder_from_zip,
    drop_index_artifacts,
    basic_clean,
    drop_constant_and_allnan,
    validate_dataframe,
    save_dataframe,
    load_dataframe,
    DataReadError
)


class TestReadCSVBytes:
    """Test read_csv_bytes function."""

    def test_valid_csv(self):
        """Test reading valid CSV data."""
        csv_data = b"col1,col2\n1,2\n3,4"
        df = read_csv_bytes(csv_data, "test.csv")
        assert df.shape == (2, 2)
        assert list(df.columns) == ["col1", "col2"]

    def test_empty_csv(self):
        """Test reading empty CSV."""
        csv_data = b"col1,col2\n"
        df = read_csv_bytes(csv_data, "test.csv")
        assert df.shape == (0, 2)

    def test_invalid_csv(self):
        """Test reading invalid CSV data."""
        with pytest.raises(DataReadError):
            read_csv_bytes(b"not a csv", "test.csv")


class TestReadZip:
    """Test read_csv_folder_from_zip function."""

    def test_valid_zip(self):
        """Test reading valid ZIP with CSV files."""
        # Create ZIP in memory
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, 'w') as zf:
            zf.writestr("file1.csv", "col1,col2\n1,2\n3,4")
            zf.writestr("file2.csv", "col1,col2\n5,6\n7,8")

        zip_bytes = zip_buffer.getvalue()
        df = read_csv_folder_from_zip(zip_bytes)
        assert df.shape == (4, 2)

    def test_empty_zip(self):
        """Test reading ZIP with no CSV files."""
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, 'w') as zf:
            zf.writestr("file.txt", "not a csv")

        with pytest.raises(DataReadError):
            read_csv_folder_from_zip(zip_buffer.getvalue())

    def test_invalid_zip(self):
        """Test reading invalid ZIP data."""
        with pytest.raises(DataReadError):
            read_csv_folder_from_zip(b"not a zip")


class TestDropIndexArtifacts:
    """Test drop_index_artifacts function."""

    def test_drop_unnamed(self):
        """Test dropping Unnamed: 0 column."""
        df = pd.DataFrame({"Unnamed: 0": [0, 1], "col1": [1, 2]})
        result = drop_index_artifacts(df)
        assert "Unnamed: 0" not in result.columns
        assert "col1" in result.columns

    def test_drop_index_column(self):
        """Test dropping index column."""
        df = pd.DataFrame({"index": [0, 1], "col1": [1, 2]})
        result = drop_index_artifacts(df)
        assert "index" not in result.columns
        assert "col1" in result.columns

    def test_no_artifacts(self):
        """Test with no index artifacts."""
        df = pd.DataFrame({"col1": [1, 2], "col2": [3, 4]})
        result = drop_index_artifacts(df)
        assert result.equals(df)

    def test_inplace(self):
        """Test inplace modification."""
        df = pd.DataFrame({"Unnamed: 0": [0, 1], "col1": [1, 2]})
        drop_index_artifacts(df, inplace=True)
        assert "Unnamed: 0" not in df.columns


class TestBasicClean:
    """Test basic_clean function."""

    def test_replace_inf(self):
        """Test replacing infinite values."""
        df = pd.DataFrame({"col1": [1, np.inf, -np.inf, 2]})
        result = basic_clean(df)
        assert not np.isinf(result.values).any()

    def test_fill_nan(self):
        """Test filling NaN values."""
        df = pd.DataFrame({"col1": [1, np.nan, 2]})
        result = basic_clean(df, fill_value=0)
        assert not result.isna().any().any()
        assert result["col1"][1] == 0

    def test_drop_nan_rows(self):
        """Test dropping rows with NaN."""
        df = pd.DataFrame({"col1": [1, np.nan, 2]})
        result = basic_clean(df, drop_nan_rows=True)
        assert len(result) == 2

    def test_inplace(self):
        """Test inplace modification."""
        df = pd.DataFrame({"col1": [1, np.nan, 2]})
        basic_clean(df, inplace=True)
        assert not df.isna().any().any()


class TestDropConstantAndAllNan:
    """Test drop_constant_and_allnan function."""

    def test_drop_constant(self):
        """Test dropping constant columns."""
        df = pd.DataFrame({
            "constant": [1, 1, 1],
            "variable": [1, 2, 3]
        })
        result = drop_constant_and_allnan(df)
        assert "constant" not in result.columns
        assert "variable" in result.columns

    def test_drop_all_nan(self):
        """Test dropping all-NaN columns."""
        df = pd.DataFrame({
            "nan_col": [np.nan, np.nan, np.nan],
            "valid": [1, 2, 3]
        })
        result = drop_constant_and_allnan(df)
        assert "nan_col" not in result.columns
        assert "valid" in result.columns

    def test_no_drop(self):
        """Test with no columns to drop."""
        df = pd.DataFrame({
            "col1": [1, 2, 3],
            "col2": [4, 5, 6]
        })
        result = drop_constant_and_allnan(df)
        assert result.equals(df)


class TestValidateDataFrame:
    """Test validate_dataframe function."""

    def test_valid_dataframe(self):
        """Test valid DataFrame."""
        df = pd.DataFrame({"col1": [1, 2], "col2": [3, 4]})
        validate_dataframe(df)  # Should not raise

    def test_min_rows(self):
        """Test minimum rows validation."""
        df = pd.DataFrame({"col1": [1]})
        with pytest.raises(ValueError, match="minimum 2 required"):
            validate_dataframe(df, min_rows=2)

    def test_min_cols(self):
        """Test minimum columns validation."""
        df = pd.DataFrame({"col1": [1, 2]})
        with pytest.raises(ValueError, match="minimum 2 required"):
            validate_dataframe(df, min_cols=2)

    def test_required_cols(self):
        """Test required columns validation."""
        df = pd.DataFrame({"col1": [1, 2]})
        with pytest.raises(ValueError, match="Missing required columns"):
            validate_dataframe(df, required_cols=["col1", "col2"])

    def test_max_rows(self):
        """Test maximum rows validation."""
        df = pd.DataFrame({"col1": range(10)})
        with pytest.raises(ValueError, match="maximum 5 allowed"):
            validate_dataframe(df, max_rows=5)

    def test_empty_dataframe(self):
        """Test empty DataFrame validation."""
        df = pd.DataFrame()
        with pytest.raises(ValueError, match="DataFrame is empty"):
            validate_dataframe(df)

    def test_all_nan(self):
        """Test all-NaN DataFrame validation."""
        df = pd.DataFrame({"col1": [np.nan, np.nan]})
        with pytest.raises(ValueError, match="contains only NaN"):
            validate_dataframe(df)


class TestSaveLoadDataFrame:
    """Test save_dataframe and load_dataframe functions."""

    def test_csv_round_trip(self, tmp_path):
        """Test saving and loading CSV."""
        df = pd.DataFrame({"col1": [1, 2], "col2": [3, 4]})
        file_path = tmp_path / "test.csv"

        save_dataframe(df, file_path, format="csv", index=False)
        loaded_df = load_dataframe(file_path)

        pd.testing.assert_frame_equal(df, loaded_df)

    def test_json_round_trip(self, tmp_path):
        """Test saving and loading JSON."""
        df = pd.DataFrame({"col1": [1, 2], "col2": [3, 4]})
        file_path = tmp_path / "test.json"

        save_dataframe(df, file_path, format="json")
        loaded_df = load_dataframe(file_path)

        pd.testing.assert_frame_equal(df, loaded_df)

    def test_auto_detect_format(self, tmp_path):
        """Test auto-detecting file format."""
        df = pd.DataFrame({"col1": [1, 2], "col2": [3, 4]})
        csv_path = tmp_path / "test.csv"

        save_dataframe(df, csv_path, format="csv", index=False)
        loaded_df = load_dataframe(csv_path)  # Should auto-detect CSV

        pd.testing.assert_frame_equal(df, loaded_df)

    def test_invalid_format(self, tmp_path):
        """Test invalid format."""
        df = pd.DataFrame({"col1": [1, 2]})
        with pytest.raises(ValueError, match="Unsupported format"):
            save_dataframe(df, tmp_path / "test.txt", format="invalid")

    def test_file_not_found(self):
        """Test loading non-existent file."""
        with pytest.raises(IOError, match="File not found"):
            load_dataframe("nonexistent.csv")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])