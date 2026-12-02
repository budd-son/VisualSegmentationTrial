import tempfile
import unittest
from pathlib import Path

from src.utils.config import load_config


class ConfigTests(unittest.TestCase):
    def test_valid_config_loads_nested_values(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "config.yaml"
            path.write_text(
                "paths:\n"
                "  raw: videos\n"
                "grouping:\n"
                "  lookback: 5\n"
                "  min_distance: 2\n"
                "  threshold:\n"
                "    hsv: 0.3\n"
                "    clip: 0.1\n"
                "    dino: -0.1\n",
                encoding="utf-8",
            )
            config = load_config(path)
        self.assertEqual(config.paths.raw, "videos")
        self.assertEqual(config.grouping.lookback, 5)
        self.assertEqual(config.grouping.min_distance, 2)
        self.assertAlmostEqual(config.grouping.threshold.hsv, 0.3)

    def test_unknown_config_key_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "config.yaml"
            path.write_text(
                "grouping:\n"
                "  lookbak: 3\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_config(path)

    def test_out_of_range_threshold_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "config.yaml"
            path.write_text(
                "grouping:\n"
                "  threshold:\n"
                "    hsv: 1.5\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_config(path)


if __name__ == "__main__":
    unittest.main()
