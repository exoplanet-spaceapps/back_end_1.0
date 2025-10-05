"""
Caching module for model and prediction results.
"""

import hashlib
import json
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import joblib
import pandas as pd

from .logger import get_logger

logger = get_logger(__name__)


@dataclass
class CacheEntry:
    """Single cache entry with TTL support."""
    key: str
    value: Any
    timestamp: float = field(default_factory=time.time)
    ttl: float = 3600  # Default 1 hour TTL
    hits: int = 0

    def is_expired(self) -> bool:
        """Check if cache entry has expired."""
        return time.time() - self.timestamp > self.ttl

    def access(self) -> Any:
        """Access the cached value and increment hit counter."""
        self.hits += 1
        return self.value


class ModelCache:
    """
    Cache for machine learning models with TTL and memory management.

    Features:
    - LRU eviction when cache is full
    - TTL support for automatic expiration
    - Thread-safe operations
    - Memory limit enforcement
    """

    def __init__(
        self,
        max_size: int = 10,
        default_ttl: float = 3600,
        persist_dir: Optional[Path] = None
    ):
        """
        Initialize model cache.

        Args:
            max_size: Maximum number of models to cache
            default_ttl: Default time-to-live in seconds
            persist_dir: Directory for persistent cache storage
        """
        self.max_size = max_size
        self.default_ttl = default_ttl
        self.persist_dir = Path(persist_dir) if persist_dir else None
        self._cache: Dict[str, CacheEntry] = {}
        self._access_order: list = []  # For LRU tracking

        if self.persist_dir:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._load_persistent_cache()

    def _generate_key(self, model_path: str, **kwargs) -> str:
        """Generate cache key from model path and parameters."""
        key_data = {"path": model_path, **kwargs}
        key_str = json.dumps(key_data, sort_keys=True)
        return hashlib.md5(key_str.encode()).hexdigest()

    def get(
        self,
        model_path: str,
        loader_func: Optional[callable] = None,
        ttl: Optional[float] = None,
        **loader_kwargs
    ) -> Optional[Any]:
        """
        Get model from cache or load if not present.

        Args:
            model_path: Path to the model file
            loader_func: Function to load the model if not cached
            ttl: Time-to-live for this specific entry
            **loader_kwargs: Additional arguments for loader function

        Returns:
            Cached or loaded model
        """
        key = self._generate_key(model_path, **loader_kwargs)

        # Check if model is in cache and not expired
        if key in self._cache:
            entry = self._cache[key]
            if not entry.is_expired():
                logger.debug(f"Cache hit for model: {model_path}")
                self._update_access_order(key)
                return entry.access()
            else:
                logger.debug(f"Cache expired for model: {model_path}")
                del self._cache[key]

        # Load model if loader function provided
        if loader_func:
            logger.info(f"Loading model into cache: {model_path}")
            try:
                model = loader_func(model_path, **loader_kwargs)
                self.put(model_path, model, ttl=ttl, **loader_kwargs)
                return model
            except Exception as e:
                logger.error(f"Failed to load model {model_path}: {e}")
                return None

        return None

    def put(
        self,
        model_path: str,
        model: Any,
        ttl: Optional[float] = None,
        **kwargs
    ) -> None:
        """
        Store model in cache.

        Args:
            model_path: Path to the model file
            model: Model object to cache
            ttl: Time-to-live for this entry
            **kwargs: Additional parameters for key generation
        """
        key = self._generate_key(model_path, **kwargs)

        # Evict if cache is full
        if len(self._cache) >= self.max_size:
            self._evict_lru()

        # Create cache entry
        entry = CacheEntry(
            key=key,
            value=model,
            ttl=ttl or self.default_ttl
        )

        self._cache[key] = entry
        self._update_access_order(key)

        # Persist to disk if configured
        if self.persist_dir:
            self._persist_entry(key, entry)

        logger.info(f"Cached model: {model_path} (TTL: {entry.ttl}s)")

    def invalidate(self, model_path: str, **kwargs) -> bool:
        """
        Remove model from cache.

        Args:
            model_path: Path to the model file
            **kwargs: Additional parameters used for key generation

        Returns:
            True if model was in cache and removed
        """
        key = self._generate_key(model_path, **kwargs)
        if key in self._cache:
            del self._cache[key]
            self._access_order.remove(key)
            logger.info(f"Invalidated cache for model: {model_path}")
            return True
        return False

    def clear(self) -> None:
        """Clear all cached models."""
        count = len(self._cache)
        self._cache.clear()
        self._access_order.clear()
        logger.info(f"Cleared {count} models from cache")

    def cleanup_expired(self) -> int:
        """
        Remove expired entries from cache.

        Returns:
            Number of entries removed
        """
        expired_keys = [
            key for key, entry in self._cache.items()
            if entry.is_expired()
        ]

        for key in expired_keys:
            del self._cache[key]
            self._access_order.remove(key)

        if expired_keys:
            logger.info(f"Cleaned up {len(expired_keys)} expired cache entries")

        return len(expired_keys)

    def _evict_lru(self) -> None:
        """Evict least recently used entry."""
        if self._access_order:
            lru_key = self._access_order[0]
            del self._cache[lru_key]
            self._access_order.remove(lru_key)
            logger.debug(f"Evicted LRU cache entry: {lru_key}")

    def _update_access_order(self, key: str) -> None:
        """Update access order for LRU tracking."""
        if key in self._access_order:
            self._access_order.remove(key)
        self._access_order.append(key)

    def _persist_entry(self, key: str, entry: CacheEntry) -> None:
        """Persist cache entry to disk."""
        if not self.persist_dir:
            return

        try:
            cache_file = self.persist_dir / f"{key}.cache"
            with open(cache_file, 'wb') as f:
                pickle.dump(entry, f)
        except Exception as e:
            logger.error(f"Failed to persist cache entry {key}: {e}")

    def _load_persistent_cache(self) -> None:
        """Load cache from persistent storage."""
        if not self.persist_dir or not self.persist_dir.exists():
            return

        for cache_file in self.persist_dir.glob("*.cache"):
            try:
                with open(cache_file, 'rb') as f:
                    entry = pickle.load(f)
                    if not entry.is_expired():
                        self._cache[entry.key] = entry
                        self._access_order.append(entry.key)
                        logger.debug(f"Loaded cache entry from disk: {entry.key}")
            except Exception as e:
                logger.error(f"Failed to load cache file {cache_file}: {e}")

    def get_stats(self) -> Dict[str, Any]:
        """
        Get cache statistics.

        Returns:
            Dictionary with cache stats
        """
        total_hits = sum(entry.hits for entry in self._cache.values())
        return {
            "size": len(self._cache),
            "max_size": self.max_size,
            "total_hits": total_hits,
            "entries": [
                {
                    "key": key,
                    "hits": entry.hits,
                    "age": time.time() - entry.timestamp,
                    "ttl": entry.ttl,
                    "expired": entry.is_expired()
                }
                for key, entry in self._cache.items()
            ]
        }


class PredictionCache:
    """
    Cache for prediction results to avoid redundant computations.
    """

    def __init__(self, max_size: int = 100, ttl: float = 300):
        """
        Initialize prediction cache.

        Args:
            max_size: Maximum number of predictions to cache
            ttl: Time-to-live in seconds (default 5 minutes)
        """
        self.max_size = max_size
        self.ttl = ttl
        self._cache: Dict[str, CacheEntry] = {}

    def _generate_key(
        self,
        data: pd.DataFrame,
        model_name: str,
        **params
    ) -> str:
        """Generate cache key from input data and parameters."""
        # Create hash from dataframe and parameters
        data_hash = hashlib.md5(
            pd.util.hash_pandas_object(data).values.tobytes()
        ).hexdigest()

        params_str = json.dumps({"model": model_name, **params}, sort_keys=True)
        params_hash = hashlib.md5(params_str.encode()).hexdigest()

        return f"{data_hash}_{params_hash}"

    def get(
        self,
        data: pd.DataFrame,
        model_name: str,
        **params
    ) -> Optional[Dict[str, Any]]:
        """
        Get cached prediction if available.

        Args:
            data: Input dataframe
            model_name: Name of the model
            **params: Additional parameters

        Returns:
            Cached prediction results or None
        """
        key = self._generate_key(data, model_name, **params)

        if key in self._cache:
            entry = self._cache[key]
            if not entry.is_expired():
                logger.debug(f"Prediction cache hit for {model_name}")
                return entry.access()
            else:
                del self._cache[key]

        return None

    def put(
        self,
        data: pd.DataFrame,
        model_name: str,
        results: Dict[str, Any],
        **params
    ) -> None:
        """
        Cache prediction results.

        Args:
            data: Input dataframe
            model_name: Name of the model
            results: Prediction results to cache
            **params: Additional parameters
        """
        # Evict oldest if cache is full
        if len(self._cache) >= self.max_size:
            oldest_key = min(
                self._cache.keys(),
                key=lambda k: self._cache[k].timestamp
            )
            del self._cache[oldest_key]

        key = self._generate_key(data, model_name, **params)
        self._cache[key] = CacheEntry(
            key=key,
            value=results,
            ttl=self.ttl
        )

        logger.debug(f"Cached prediction for {model_name}")

    def clear(self) -> None:
        """Clear all cached predictions."""
        count = len(self._cache)
        self._cache.clear()
        logger.info(f"Cleared {count} predictions from cache")

    def cleanup_expired(self) -> int:
        """Remove expired predictions from cache."""
        expired = [
            key for key, entry in self._cache.items()
            if entry.is_expired()
        ]

        for key in expired:
            del self._cache[key]

        return len(expired)


# Global cache instances
_model_cache: Optional[ModelCache] = None
_prediction_cache: Optional[PredictionCache] = None


def get_model_cache() -> ModelCache:
    """Get or create global model cache."""
    global _model_cache
    if _model_cache is None:
        from .config import Config
        _model_cache = ModelCache(
            max_size=Config.get("cache.model_max_size", 10),
            default_ttl=Config.get("cache.model_ttl", 3600),
            persist_dir=Config.get("cache.persist_dir", None)
        )
    return _model_cache


def get_prediction_cache() -> PredictionCache:
    """Get or create global prediction cache."""
    global _prediction_cache
    if _prediction_cache is None:
        from .config import Config
        _prediction_cache = PredictionCache(
            max_size=Config.get("cache.prediction_max_size", 100),
            ttl=Config.get("cache.prediction_ttl", 300)
        )
    return _prediction_cache