"""Где лежат данные каждого корпуса. Единственное место с путями.

    ovsd: data/                       (ground_truth, shots, speech, result_*)
    rai : experiments/rai_scuola/     (то же самое)
Кэш сигнатур общий: data/signatures_cache/<видео>_<метод>.pkl (имена видео не пересекаются).
"""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SIGNATURES_DIR = ROOT / "data" / "signatures_cache"
METHODS = ("hsv", "clip", "dino")


@dataclass(frozen=True)
class Dataset:
    name: str
    base: Path

    @property
    def gt_dir(self) -> Path:
        return self.base / "ground_truth"

    @property
    def shots_dir(self) -> Path:
        return self.base / "shots"

    @property
    def speech_dir(self) -> Path:
        return self.base / "speech"

    @property
    def results_dir(self) -> Path:
        """Таблицы и графики оценки: results/<корпус>/"""
        return ROOT / "results" / self.name

    def result_dir(self, method: str) -> Path:
        """Предсказания метода: <base>/result_<метод>/<видео>_data.csv"""
        return self.base / f"result_{method}"

    def videos(self, exclude=()) -> list[str]:
        names = [p.stem for p in self.gt_dir.glob("*.csv") if p.stem not in set(exclude)]
        if names and all(n.isdigit() for n in names):      # Rai: 1, 2, ..., 10
            return sorted(names, key=int)
        return sorted(names)


DATASETS = {
    "ovsd": Dataset("ovsd", ROOT / "data"),
    "rai": Dataset("rai", ROOT / "experiments" / "rai_scuola"),
}


def get_datasets(names=None) -> list[Dataset]:
    """names=None: все корпуса, у которых есть разметка."""
    names = names or list(DATASETS)
    unknown = [n for n in names if n not in DATASETS]
    if unknown:
        raise SystemExit(f"Неизвестный корпус {unknown}; доступны: {list(DATASETS)}")
    return [DATASETS[n] for n in names if DATASETS[n].gt_dir.is_dir()]
