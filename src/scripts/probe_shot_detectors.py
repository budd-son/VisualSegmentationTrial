"""Сравнение ContentDetector с AdaptiveDetector и детектором затемнений.

Считает, сколько GT-границ попадает в 1 с от склейки. Кэш data/shots не трогает:
результаты пишет в results/shot_probe/.
"""
import argparse
import csv
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.matchs.matchs_bound import SceneEvaluator
from src.scene_detect import make_detector
from scenedetect import detect

OUT_DIR = PROJECT_ROOT / "results" / "shot_probe"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
SHOTS_DIR = PROJECT_ROOT / "data" / "shots"
GT_DIR = PROJECT_ROOT / "data" / "ground_truth"
EXTS = [".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv"]
REACH = 1.0


def find_video(stem: str) -> Path:
    for ext in EXTS:
        path = RAW_DIR / f"{stem}{ext}"
        if path.exists():
            return path
    raise FileNotFoundError(stem)


def shot_times_from_scenes(scenes) -> list[float]:
    times = []
    for start, end in scenes:
        a = float(start.seconds) if hasattr(start, "seconds") else float(start)
        b = float(end.seconds) if hasattr(end, "seconds") else float(end)
        times.append(a)
        if b > a:
            times.append(b)
    return sorted(set(times))


def load_content_times(stem: str) -> list[float]:
    path = SHOTS_DIR / f"{stem}_shots.csv"
    out = []
    with open(path, encoding="utf-8") as f:
        for row in csv.reader(f):
            try:
                out.append(float(row[0]))
            except (ValueError, IndexError):
                pass
    return sorted(set(out))


def unreachable(gt, shots, tol=REACH) -> int:
    if not gt:
        return 0
    mask = SceneEvaluator._reachable_mask(gt, shots, tol)
    if mask is None:
        return len(gt)
    return sum(1 for m in mask if not m)


def run_detector(video: Path, name: str):
    scenes = detect(str(video), make_detector(name), show_progress=True)
    times = shot_times_from_scenes(scenes)
    out = OUT_DIR / f"{video.stem}_{name}.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time"])
        for t in times:
            w.writerow([f"{t:.3f}"])
    return times


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", nargs="+", required=True)
    parser.add_argument("--detectors", nargs="+", default=["adaptive", "fade"])
    args = parser.parse_args()

    ev = SceneEvaluator()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"{'film':<28} {'det':<22} {'times':>6} {'gt':>4} {'unreach':>8}")

    for stem in args.videos:
        ends = ev._read_scene_ends(str(GT_DIR / f"{stem}.csv"))
        gt = ends[:-1]
        content = load_content_times(stem)
        sets = {"content": content}
        video = find_video(stem)
        for name in args.detectors:
            sets[name] = run_detector(video, name)
        sets["content+fade"] = sorted(set(content) | set(sets.get("fade", [])))
        sets["content+adaptive"] = sorted(set(content) | set(sets.get("adaptive", [])))
        for name, times in sets.items():
            bad = unreachable(gt, times)
            print(f"{stem:<28} {name:<22} {len(times):6d} {len(gt):4d} {bad:8d}")


if __name__ == "__main__":
    main()
