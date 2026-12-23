"""``MaskArrayCache`` under threads (``warm_cache`` loads studies in a thread pool). The races are forced with events,
not with luck: the first two tests fail on the cache without a lock."""

from __future__ import annotations

import pickle
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from mribreast.imaging.masks.local import MaskArrayCache

WAIT = 30.0      # upper limit of a wait that ends at once when the code is right


def _mask(value: int = 1) -> np.ndarray:
    return np.full((2, 2), value, np.uint8)


def test_entry_evicted_by_another_thread_during_a_hit():
    """Unlocked: found by ``get``, evicted by the other thread, then ``move_to_end`` raises KeyError."""
    cache, found, evicted = MaskArrayCache(1), threading.Event(), threading.Event()
    cache.entry(("a",), _mask)
    reader = threading.get_ident()

    class Paused(OrderedDict):
        def get(self, key, default=None):
            value = super().get(key, default)
            if threading.get_ident() == reader:
                found.set()
                evicted.wait(0.5)        # with the lock the other thread cannot evict now, and this wait runs out
            return value

    cache._entries = Paused(cache._entries)

    def other():
        assert found.wait(WAIT)
        cache.entry(("b",), lambda: _mask(2))
        evicted.set()

    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(other)
        assert cache.entry(("a",), _mask).array[0, 0] == 1
        job.result(WAIT)
    assert list(cache._entries) == [("b",)]


def test_two_threads_decode_one_file_once():
    cache, started, second, release = MaskArrayCache(2), threading.Event(), threading.Event(), threading.Event()

    def slow():
        started.set()
        assert release.wait(WAIT)
        return _mask()

    def duplicate():
        second.set()
        return _mask()

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(cache.entry, ("a",), slow)
        assert started.wait(WAIT)
        waiting = pool.submit(cache.entry, ("a",), duplicate)
        duplicated = second.wait(0.5)
        release.set()
        assert first.result(WAIT) is waiting.result(WAIT)
    assert not duplicated and cache.loads == 1 and len(cache) == 1


def test_other_files_load_while_one_is_being_read():
    cache, started, release = MaskArrayCache(1), threading.Event(), threading.Event()

    def slow():
        started.set()
        assert release.wait(WAIT)
        return _mask()

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(cache.entry, ("a",), slow)
        assert started.wait(WAIT)
        try:
            assert pool.submit(cache.entry, ("b",), lambda: _mask(2)).result(WAIT).array[0, 0] == 2
        finally:
            release.set()
        assert first.result(WAIT).array[0, 0] == 1
    assert len(cache) == 1 and cache.loads == 2 and cache.nbytes() == 4        # still bounded


def test_failed_load_is_reported_to_its_caller_and_retried_by_the_waiting_thread():
    cache, started, release = MaskArrayCache(2), threading.Event(), threading.Event()

    def broken():
        started.set()
        assert release.wait(WAIT)
        raise OSError("unreadable")

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(cache.entry, ("a",), broken)
        assert started.wait(WAIT)
        waiting = pool.submit(cache.entry, ("a",), _mask)
        release.set()
        with pytest.raises(OSError, match="unreadable"):
            first.result(WAIT)
        assert waiting.result(WAIT).array[0, 0] == 1
    assert cache.loads == 1 and not cache._loading


def test_cache_pickles_empty():
    cache = MaskArrayCache(3)
    cache.entry(("a",), _mask)
    clone = pickle.loads(pickle.dumps(cache))
    assert clone.capacity == 3 and len(clone) == 0 and clone.loads == 0
    assert clone.entry(("a",), _mask).array.shape == (2, 2)
