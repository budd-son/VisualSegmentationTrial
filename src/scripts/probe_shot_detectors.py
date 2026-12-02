"""Compare shot-boundary reachability for content, adaptive and fade detectors."""
import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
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
    matches = [
        RAW_DIR / f"{stem}{extension}"
        for extension in EXTS
        if (RAW_DIR / f"{stem}{extension}").is_file()
    ]
    if len(matches) > 1:
        raise RuntimeError(f"Multiple raw video files found for {stem}: {matches}")
    if not matches:
        raise FileNotFoundError(f"Raw video not found for {stem}")
    return matches[0]


def shot_times_from_scenes(scenes) -> list[float]:
    # Only starts of scenes after the first scene are actual cut candidates.
    times = []
    for start, _ in list(scenes)[1:]:
        value = float(start.get_seconds()) if hasattr(start, "get_seconds") else (
            float(start.seconds) if hasattr(start, "seconds") else float(start)
        )
        times.append(value)
    return sorted(set(times))


def load_content_times(stem: str) -> list[float]:
    path = SHOTS_DIR / f"{stem}_shots.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    values = []
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.reader(file):
            try:
                value = float(row[0])
            except (ValueError, IndexError):
                continue
            if value > 1e-9:
                values.append(value)
    return sorted(set(values))


def unreachable(gt, shot_times, annotated_end, tolerance=REACH) -> int:
    if not gt:
        return 0
    # Detector output contains actual cuts only; prepend the initial frame.
    mask = SceneEvaluator._reachable_mask(
        gt, [0.0, *shot_times], tolerance, scene_end=annotated_end
    )
    return sum(not reachable for reachable in mask)

def run_detector(video: Path, name: str):
    scenes = detect(str(video), make_detector(name), show_progress=True)
    times = shot_times_from_scenes(scenes)
    out_path = OUT_DIR / f"{video.stem}_{name}.csv"
    with out_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["time"])
        writer.writerows([[f"{time:.3f}"] for time in times])
    return times


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", nargs="+", required=True)
    parser.add_argument("--detectors", nargs="+", default=["adaptive", "fade"])
    args = parser.parse_args()

    evaluator = SceneEvaluator()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"{'film':<28} {'detector':<22} {'cuts':>6} {'gt':>4} {'unreach':>8}")

    for stem in args.videos:
        gt_ends = evaluator._read_scene_ends(GT_DIR / f"{stem}.csv")
        if not gt_ends:
            raise ValueError(f"Missing/empty GT for {stem}")
        gt = gt_ends[:-1]
        annotated_end = gt_ends[-1]
        content = load_content_times(stem)
        detector_sets = {"content": content}
        video = find_video(stem)
        for detector_name in args.detectors:
            detector_sets[detector_name] = run_detector(video, detector_name)

        if "fade" in detector_sets:
            detector_sets["content+fade"] = sorted(set(content) | set(detector_sets["fade"]))
        if "adaptive" in detector_sets:
            detector_sets["content+adaptive"] = sorted(
                set(content) | set(detector_sets["adaptive"])
            )

        for detector_name, times in detector_sets.items():
            annotated_times = [
                time for time in times if time <= annotated_end
            ]
            missing = unreachable(gt, annotated_times, annotated_end)
            print(
                f"{stem:<28} {detector_name:<22} {len(annotated_times):6d} "
                f"{len(gt):4d} {missing:8d}"
            )


if __name__ == "__main__":
    main()
