"""Загрузка config.yaml в объект с доступом через точку: cfg.grouping.threshold.hsv.

Старые обращения к cfg.* продолжают работать; добавлены секции shots, loo, fusion,
evaluation, baselines, speech.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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
    frame_step: int = 30


@dataclass
class DinoConfig:
    frame_step: int = 30


@dataclass
class SignatureConfig:
    hsv: HSVConfig = field(default_factory=HSVConfig)
    clip: ClipConfig = field(default_factory=ClipConfig)
    dino: DinoConfig = field(default_factory=DinoConfig)


@dataclass
class ShotsConfig:
    detector: str = "content"
    threshold: float = 30.0
    min_scene_len: int = 15


@dataclass
class ThresholdConfig:
    hsv: float = 0.4
    clip: float = 0.6
    dino: float = 0.4


@dataclass
class GroupingConfig:
    threshold: ThresholdConfig = field(default_factory=ThresholdConfig)
    lookback: int = 5
    min_duration: float = 5.0
    min_shots: int = 2
    k: float = 1.0


@dataclass
class GridConfig:
    start: float = 0.05
    stop: float = 0.95
    step: float = 0.05


@dataclass
class LooConfig:
    hsv: GridConfig = field(default_factory=lambda: GridConfig(0.05, 0.95, 0.05))
    clip: GridConfig = field(default_factory=lambda: GridConfig(-0.30, 0.95, 0.05))
    dino: GridConfig = field(default_factory=lambda: GridConfig(-0.30, 0.95, 0.05))


@dataclass
class FusionConfig:
    grid_z: GridConfig = field(default_factory=lambda: GridConfig(-0.5, 5.0, 0.125))      # пороги оконной оценки (z-оценка)
    grid_logit: GridConfig = field(default_factory=lambda: GridConfig(-5.0, 3.0, 0.1))    # пороги слияния (логит)
    window_ks: list = field(default_factory=lambda: [2, 5])
    nms_radius: int = 1
    C: float = 0.3
    max_iter: int = 2000
    protocol: str = "auto"
    window_methods: bool = True


@dataclass
class BootstrapConfig:
    n: int = 2000
    seed: int = 0


@dataclass
class EvaluationConfig:
    primary: str = "ovsd"
    reach_tol_sec: float = 1.0
    tolerances: list = field(default_factory=lambda: [0, 1])
    exclude: list = field(default_factory=lambda: ["Honey", "Lord_Meia"])
    bootstrap: BootstrapConfig = field(default_factory=BootstrapConfig)
    random_iter: int = 200
    random_seed: int = 0
    ref: str = "grid"


@dataclass
class BaselinesConfig:
    grid_step: float = 30.0
    random_seed: int = 0


@dataclass
class VadConfig:
    threshold: float = 0.5
    min_speech_ms: int = 250
    min_silence_ms: int = 100
    speech_pad_ms: int = 30
    merge_gap_sec: float = 0.3
    min_interval_sec: float = 0.3


@dataclass
class SpeechConfig:
    enabled: Any = "auto"
    window_sec: float = 3.0
    edge_cap_sec: float = 30.0
    hard_margin_sec: float = 0.0
    vad: VadConfig = field(default_factory=VadConfig)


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
    video_exts: list = field(default_factory=lambda: [".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv"])
    signature: SignatureConfig = field(default_factory=SignatureConfig)
    shots: ShotsConfig = field(default_factory=ShotsConfig)
    grouping: GroupingConfig = field(default_factory=GroupingConfig)
    loo: LooConfig = field(default_factory=LooConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    baselines: BaselinesConfig = field(default_factory=BaselinesConfig)
    speech: SpeechConfig = field(default_factory=SpeechConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


def _build(dc, data):
    """Рекурсивно строит dataclass из словаря (неизвестные ключи игнорируются)."""
    if not isinstance(data, dict):
        return data
    fields = dc.__dataclass_fields__
    kwargs = {}
    for key, value in data.items():
        if key not in fields:
            continue
        ftype = fields[key].type
        kwargs[key] = _build(ftype, value) if hasattr(ftype, "__dataclass_fields__") else value
    return dc(**kwargs)


def load_config(path: str | Path = "config.yaml") -> Config:
    path = Path(path)
    if not path.exists():
        print(f"[config] {path} не найден, использую значения по умолчанию")
        return Config()
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return _build(Config, data)
