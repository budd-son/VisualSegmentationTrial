import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.histogram_method.signature_cache import (
    _load_raw_cache,
    _save_raw_cache,
)


def _config():
    hsv = SimpleNamespace(scale=0.5, h_bins=8, s_bins=8, v_bins=8)
    return SimpleNamespace(signature=SimpleNamespace(hsv=hsv))


class SignatureCacheTests(unittest.TestCase):
    def test_npz_round_trip_without_pickle(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video = root / "film.mp4"
            video.write_bytes(b"fake video bytes")
            shots = [
                {"start_time": 0.0, "end_time": 1.0},
                {"start_time": 1.0, "end_time": 2.0},
            ]
            signatures = [
                {
                    **shot,
                    "signature": [
                        np.asarray([1.0, 0.0], dtype=np.float32),
                        np.asarray([0.0, 1.0], dtype=np.float32),
                    ],
                }
                for shot in shots
            ]
            cache = root / "film_hsv.npz"
            config = _config()

            _save_raw_cache(cache, video, "hsv", config, shots, signatures)
            loaded = _load_raw_cache(cache, video, "hsv", config, shots)

            self.assertEqual(len(loaded), 2)
            np.testing.assert_array_equal(
                loaded[0]["signature"][0], np.asarray([1.0, 0.0], dtype=np.float32)
            )
            self.assertEqual(len(loaded[1]["signature"]), 2)

    def test_cache_invalidates_when_video_changes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video = root / "film.mp4"
            video.write_bytes(b"first")
            shots = [{"start_time": 0.0, "end_time": 1.0}]
            signatures = [{
                **shots[0],
                "signature": [np.asarray([1.0, 0.0], dtype=np.float32)],
            }]
            cache = root / "film_hsv.npz"
            config = _config()

            _save_raw_cache(cache, video, "hsv", config, shots, signatures)
            video.write_bytes(b"changed source video")
            loaded = _load_raw_cache(cache, video, "hsv", config, shots)
            self.assertIsNone(loaded)

    def test_legacy_or_corrupt_cache_is_not_unpickled(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video = root / "film.mp4"
            video.write_bytes(b"video")
            cache = root / "film_hsv.npz"
            cache.write_bytes(b"not an npz archive")
            shots = [{"start_time": 0.0, "end_time": 1.0}]
            self.assertIsNone(
                _load_raw_cache(cache, video, "hsv", _config(), shots)
            )


if __name__ == "__main__":
    unittest.main()
