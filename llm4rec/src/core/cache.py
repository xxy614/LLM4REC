"""Caching layer for recommendation results."""
import hashlib
import json
import logging
from collections import OrderedDict
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class LRUCache:
    """
    Least Recently Used cache for recommendation results.
    Stores computed results to avoid redundant computations.
    """

    def __init__(self, capacity: int = 100):
        """
        Initialize cache with specified capacity.

        Args:
            capacity: Maximum number of entries to store
        """
        self._cache: OrderedDict = OrderedDict()
        self._capacity = capacity
        self._hits = 0
        self._misses = 0

    def get(self, key: str) -> Optional[List[Dict[str, Any]]]:
        """
        Retrieve cached result if exists.

        Args:
            key: Cache key

        Returns:
            Cached value or None if not found
        """
        if key in self._cache:
            self._hits += 1
            self._cache.move_to_end(key)
            return self._cache[key]

        self._misses += 1
        return None

    def put(self, key: str, value: List[Dict[str, Any]]) -> None:
        """
        Store result in cache.

        Args:
            key: Cache key
            value: Result to cache
        """
        if key in self._cache:
            self._cache.move_to_end(key)

        self._cache[key] = value

        if len(self._cache) > self._capacity:
            self._cache.popitem(last=False)

    def clear(self) -> None:
        """Clear all cached entries."""
        self._cache.clear()
        self._hits = 0
        self._misses = 0

    def stats(self) -> Dict[str, Any]:
        """Return cache performance statistics."""
        total = self._hits + self._misses
        hit_rate = self._hits / total if total > 0 else 0.0

        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": hit_rate,
            "size": len(self._cache),
            "capacity": self._capacity
        }


def generate_cache_key(keywords: List[str], top_k: int) -> str:
    """
    Generate deterministic cache key from query parameters.

    Args:
        keywords: Query keywords
        top_k: Number of results

    Returns:
        SHA256 hash string as cache key
    """
    normalized = sorted(set(k.lower().strip() for k in keywords))
    payload = json.dumps({"keywords": normalized, "k": top_k}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


_cache_instance = None


def get_cache(capacity: int = 100) -> LRUCache:
    """
    Access global cache instance.

    Args:
        capacity: Cache size (only used on first call)

    Returns:
        Shared LRUCache instance
    """
    global _cache_instance
    if _cache_instance is None:
        _cache_instance = LRUCache(capacity)
    return _cache_instance
