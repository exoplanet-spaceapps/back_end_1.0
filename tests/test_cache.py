"""
Tests for the cache module.
"""

import time
import tempfile
from pathlib import Path

import pytest
import pandas as pd
import numpy as np
import joblib

from back_end_1_0.cache import (
    CacheEntry,
    ModelCache,
    PredictionCache,
    get_model_cache,
    get_prediction_cache
)


class TestCacheEntry:
    """Test CacheEntry class."""

    def test_creation(self):
        """Test cache entry creation."""
        entry = CacheEntry(key="test", value="data", ttl=60)
        assert entry.key == "test"
        assert entry.value == "data"
        assert entry.ttl == 60
        assert entry.hits == 0
        assert not entry.is_expired()

    def test_expiration(self):
        """Test cache entry expiration."""
        entry = CacheEntry(key="test", value="data", ttl=0.1)
        assert not entry.is_expired()
        time.sleep(0.2)
        assert entry.is_expired()

    def test_access(self):
        """Test accessing cache entry."""
        entry = CacheEntry(key="test", value="data")
        assert entry.access() == "data"
        assert entry.hits == 1
        entry.access()
        assert entry.hits == 2


class TestModelCache:
    """Test ModelCache class."""

    def test_initialization(self):
        """Test cache initialization."""
        cache = ModelCache(max_size=5, default_ttl=60)
        assert cache.max_size == 5
        assert cache.default_ttl == 60
        assert len(cache._cache) == 0

    def test_get_put(self):
        """Test getting and putting models."""
        cache = ModelCache(max_size=2)

        # Put model
        model = {"type": "test_model"}
        cache.put("model1.pkl", model)
        assert len(cache._cache) == 1

        # Get model
        retrieved = cache.get("model1.pkl")
        assert retrieved == model

    def test_cache_miss(self):
        """Test cache miss."""
        cache = ModelCache()
        result = cache.get("nonexistent.pkl")
        assert result is None

    def test_loader_function(self):
        """Test loading with loader function."""
        cache = ModelCache()

        def loader(path):
            return {"loaded": path}

        model = cache.get("test.pkl", loader_func=loader)
        assert model == {"loaded": "test.pkl"}

        # Should use cache on second call
        cached = cache.get("test.pkl")
        assert cached == model

    def test_ttl_expiration(self):
        """Test TTL expiration."""
        cache = ModelCache(default_ttl=0.1)
        cache.put("model.pkl", {"data": "test"})

        assert cache.get("model.pkl") is not None
        time.sleep(0.2)
        assert cache.get("model.pkl") is None

    def test_lru_eviction(self):
        """Test LRU eviction when cache is full."""
        cache = ModelCache(max_size=2)

        cache.put("model1.pkl", {"id": 1})
        cache.put("model2.pkl", {"id": 2})
        cache.get("model1.pkl")  # Access model1

        # This should evict model2 (least recently used)
        cache.put("model3.pkl", {"id": 3})

        assert cache.get("model1.pkl") is not None
        assert cache.get("model2.pkl") is None
        assert cache.get("model3.pkl") is not None

    def test_invalidate(self):
        """Test cache invalidation."""
        cache = ModelCache()
        cache.put("model.pkl", {"data": "test"})

        assert cache.invalidate("model.pkl")
        assert cache.get("model.pkl") is None
        assert not cache.invalidate("model.pkl")

    def test_clear(self):
        """Test clearing cache."""
        cache = ModelCache()
        cache.put("model1.pkl", {"id": 1})
        cache.put("model2.pkl", {"id": 2})

        cache.clear()
        assert len(cache._cache) == 0

    def test_cleanup_expired(self):
        """Test cleaning up expired entries."""
        cache = ModelCache(default_ttl=0.1)
        cache.put("model1.pkl", {"id": 1})
        cache.put("model2.pkl", {"id": 2}, ttl=10)  # Longer TTL

        time.sleep(0.2)
        removed = cache.cleanup_expired()
        assert removed == 1
        assert cache.get("model2.pkl") is not None

    def test_get_stats(self):
        """Test getting cache statistics."""
        cache = ModelCache()
        cache.put("model.pkl", {"data": "test"})
        cache.get("model.pkl")
        cache.get("model.pkl")

        stats = cache.get_stats()
        assert stats["size"] == 1
        assert stats["total_hits"] == 2
        assert len(stats["entries"]) == 1
        assert stats["entries"][0]["hits"] == 2

    def test_persistent_cache(self, tmp_path):
        """Test persistent cache storage."""
        # Create cache with persistence
        cache1 = ModelCache(persist_dir=tmp_path)
        cache1.put("model.pkl", {"persistent": True})

        # Create new cache instance
        cache2 = ModelCache(persist_dir=tmp_path)
        assert cache2.get("model.pkl") == {"persistent": True}


class TestPredictionCache:
    """Test PredictionCache class."""

    def test_initialization(self):
        """Test prediction cache initialization."""
        cache = PredictionCache(max_size=50, ttl=120)
        assert cache.max_size == 50
        assert cache.ttl == 120

    def test_get_put(self):
        """Test getting and putting predictions."""
        cache = PredictionCache()
        df = pd.DataFrame({"col1": [1, 2, 3], "col2": [4, 5, 6]})
        result = {"predictions": [0, 1, 0]}

        cache.put(df, "test_model", result)
        cached = cache.get(df, "test_model")
        assert cached == result

    def test_different_data(self):
        """Test that different data generates different keys."""
        cache = PredictionCache()
        df1 = pd.DataFrame({"col1": [1, 2]})
        df2 = pd.DataFrame({"col1": [3, 4]})

        cache.put(df1, "model", {"pred": 1})
        cache.put(df2, "model", {"pred": 2})

        assert cache.get(df1, "model") == {"pred": 1}
        assert cache.get(df2, "model") == {"pred": 2}

    def test_different_params(self):
        """Test that different parameters generate different keys."""
        cache = PredictionCache()
        df = pd.DataFrame({"col1": [1, 2]})

        cache.put(df, "model", {"pred": 1}, threshold=0.5)
        cache.put(df, "model", {"pred": 2}, threshold=0.7)

        assert cache.get(df, "model", threshold=0.5) == {"pred": 1}
        assert cache.get(df, "model", threshold=0.7) == {"pred": 2}

    def test_max_size_eviction(self):
        """Test eviction when cache is full."""
        cache = PredictionCache(max_size=2)

        for i in range(3):
            df = pd.DataFrame({"col": [i]})
            cache.put(df, "model", {"pred": i})

        # First entry should be evicted
        df_first = pd.DataFrame({"col": [0]})
        assert cache.get(df_first, "model") is None

        # Last two should remain
        df_second = pd.DataFrame({"col": [1]})
        df_third = pd.DataFrame({"col": [2]})
        assert cache.get(df_second, "model") is not None
        assert cache.get(df_third, "model") is not None

    def test_expiration(self):
        """Test TTL expiration for predictions."""
        cache = PredictionCache(ttl=0.1)
        df = pd.DataFrame({"col": [1]})
        cache.put(df, "model", {"pred": 1})

        assert cache.get(df, "model") is not None
        time.sleep(0.2)
        assert cache.get(df, "model") is None

    def test_clear(self):
        """Test clearing prediction cache."""
        cache = PredictionCache()
        df = pd.DataFrame({"col": [1]})
        cache.put(df, "model", {"pred": 1})

        cache.clear()
        assert cache.get(df, "model") is None

    def test_cleanup_expired(self):
        """Test cleaning up expired predictions."""
        cache = PredictionCache(ttl=0.1)
        df1 = pd.DataFrame({"col": [1]})
        df2 = pd.DataFrame({"col": [2]})

        cache.put(df1, "model", {"pred": 1})
        time.sleep(0.2)
        cache.put(df2, "model", {"pred": 2})

        removed = cache.cleanup_expired()
        assert removed == 1
        assert cache.get(df2, "model") is not None


class TestGlobalCacheInstances:
    """Test global cache instances."""

    def test_model_cache_singleton(self):
        """Test that get_model_cache returns singleton."""
        cache1 = get_model_cache()
        cache2 = get_model_cache()
        assert cache1 is cache2

    def test_prediction_cache_singleton(self):
        """Test that get_prediction_cache returns singleton."""
        cache1 = get_prediction_cache()
        cache2 = get_prediction_cache()
        assert cache1 is cache2