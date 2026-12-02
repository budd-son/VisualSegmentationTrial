from dataclasses import dataclass, field
from pathlib import Path
import math
import yaml


@dataclass
class HSVConfig:
    scale: float = 0.5
    h_bins: int = 8
    s_bins: int = 8
    v_bins: int = 8


@dataclass
class SignatureConfig:
    hsv: HSVConfig = field(default_factory=HSVConfig)


@dataclass
class ThresholdConfig:
    hsv: float = 0.40
    clip: float = 0.60
    dino: float = 0.40


@dataclass
class GroupingConfig:
    threshold: ThresholdConfig = field(default_factory=ThresholdConfig)
    lookback: int = 3
    min_distance: int = 1


@dataclass
class PathsConfig:
    raw: str = "data/raw"


@dataclass
class LoggingConfig:
    level: str = "INFO"
    file: str | None = None


@dataclass
class Config:
    paths: PathsConfig = field(default_factory=PathsConfig)
    video_exts: list = field(default_factory=lambda: [
        ".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv"
    ])
    signature: SignatureConfig = field(default_factory=SignatureConfig)
    grouping: GroupingConfig = field(default_factory=GroupingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


def _build(dc, data):
    if not isinstance(data, dict):
        raise TypeError(f"Expected mapping for {dc.__name__}")
    kwargs = {}
    unknown = set(data) - set(dc.__dataclass_fields__)
    if unknown:
        raise ValueError(f"Unknown {dc.__name__} keys: {sorted(unknown)}")
    for key, value in data.items():
        field_type = dc.__dataclass_fields__[key].type
        if hasattr(field_type, "__dataclass_fields__"):
            kwargs[key] = _build(field_type, value)
        else:
            kwargs[key] = value
    return dc(**kwargs)


def load_config(path: str | Path = "config.yaml") -> Config:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open(encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Top-level config must be a mapping: {path}")

    allowed = set(Config.__dataclass_fields__)
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"Unknown top-level config keys: {sorted(unknown)}")

    cfg = Config()
    if "paths" in data:
        cfg.paths = PathsConfig(**data["paths"])
    if "video_exts" in data:
        cfg.video_exts = data["video_exts"]
    if "signature" in data:
        cfg.signature = _build(SignatureConfig, data["signature"])
    if "grouping" in data:
        cfg.grouping = _build(GroupingConfig, data["grouping"])
    if "logging" in data:
        cfg.logging = LoggingConfig(**data["logging"])

    if not isinstance(cfg.paths.raw, str) or not cfg.paths.raw.strip():
        raise ValueError("paths.raw must be a non-empty path string")
    if not isinstance(cfg.video_exts, list) or not cfg.video_exts:
        raise ValueError("video_exts must be a non-empty list")
    if any(not isinstance(ext, str) or not ext.startswith(".") for ext in cfg.video_exts):
        raise ValueError("Every video extension must be a string beginning with '.'")

    hsv = cfg.signature.hsv
    if not math.isfinite(float(hsv.scale)) or not 0 < hsv.scale <= 1:
        raise ValueError("signature.hsv.scale must be in (0, 1]")
    if min(hsv.h_bins, hsv.s_bins, hsv.v_bins) < 1:
        raise ValueError("HSV histogram bin counts must be positive")

    thresholds = cfg.grouping.threshold
    if not 0 <= thresholds.hsv <= 1:
        raise ValueError("grouping.threshold.hsv must be in [0, 1]")
    if not -1 <= thresholds.clip <= 1:
        raise ValueError("grouping.threshold.clip must be in [-1, 1]")
    if not -1 <= thresholds.dino <= 1:
        raise ValueError("grouping.threshold.dino must be in [-1, 1]")
    if cfg.grouping.lookback < 1 or cfg.grouping.min_distance < 1:
        raise ValueError("Grouping lookback and min_distance must be >= 1")

    allowed_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
    if cfg.logging.level.upper() not in allowed_levels:
        raise ValueError(f"Invalid logging.level: {cfg.logging.level}")
    if cfg.logging.file is not None and not isinstance(cfg.logging.file, str):
        raise ValueError("logging.file must be a string or null")
    return cfg
