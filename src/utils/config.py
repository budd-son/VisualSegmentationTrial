from dataclasses import dataclass, field
from pathlib import Path
import yaml


@dataclass
class HSVConfig:
    scale: float = 0.5
    frame_step: int = 5
    h_bins: int = 8
    s_bins: int = 8
    v_bins: int = 8


@dataclass
class ClipConfig:
    frame_step: int = 10


@dataclass
class DinoConfig:
    frame_step: int = 10


@dataclass
class SignatureConfig:
    hsv: HSVConfig = field(default_factory=HSVConfig)
    clip: ClipConfig = field(default_factory=ClipConfig)
    dino: DinoConfig = field(default_factory=DinoConfig)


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
    """Build nested dataclasses while ignoring unknown YAML keys."""
    if not isinstance(data, dict):
        raise TypeError(f"Expected mapping for {dc.__name__}, got {type(data).__name__}")
    fields = dc.__dataclass_fields__
    kwargs = {}
    for key, value in data.items():
        if key not in fields:
            continue
        field_type = fields[key].type
        if hasattr(field_type, "__dataclass_fields__"):
            kwargs[key] = _build(field_type, value)
        else:
            kwargs[key] = value
    return dc(**kwargs)


def load_config(path: str | Path = "config.yaml") -> Config:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open(encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Top-level config must be a YAML mapping: {path}")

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

    if cfg.grouping.lookback < 1:
        raise ValueError("grouping.lookback must be >= 1")
    if cfg.grouping.min_distance < 1:
        raise ValueError("grouping.min_distance must be >= 1")
    return cfg
