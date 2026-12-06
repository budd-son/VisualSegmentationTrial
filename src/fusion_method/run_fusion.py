"""Предсказания слияния признаков -> папки result_*, которые подхватывает ev_all.py и графики.

    python src/fusion_method/run_fusion.py                       # все корпуса, речь если она есть
    python src/fusion_method/run_fusion.py --datasets rai --speech off

Что пишется (в <корпус>/result_<имя>/<видео>_data.csv):
    win_hsv, win_clip, win_dino   оконная оценка одного признака (без слияния)
    fusion                        слияние HSV+CLIP+DINOv2 (визуальное)
    fusion_speech                 то же + мягкие признаки речи (только если речь есть у всех видео)

Корпус evaluation.primary (OVSD): leave-one-film-out. Остальные (Rai): веса с OVSD, порог
откалиброван на самом корпусе по остальным видео (protocol: auto).
"""
import argparse
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.fusion_method.features import SPEECH_FEATURES, build_features, load_film, visual_feature_names
from src.fusion_method.fusion import fit_lr, fit_window, run_calibrated, run_lofo, run_transfer
from src.utils.config import load_config
from src.utils.datasets import DATASETS, METHODS, get_datasets
from src.utils.io_util import boundaries_to_scenes, save_scenes


def write_result(ds, method, films, preds):
    """Границы (индексы склеек) -> сцены -> <корпус>/result_<method>/<видео>_data.csv."""
    out = ds.result_dir(method)
    for f in films:
        times = [float(f.start[i]) for i in preds[f.key]]
        save_scenes(boundaries_to_scenes(times, float(f.start[0]), float(f.end[-1])), str(out / f"{f.name}_data.csv"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=None, help="ovsd rai (по умолчанию все)")
    ap.add_argument("--speech", choices=["auto", "on", "off"], default=None,
                    help="речевые методы; по умолчанию как в config.yaml (speech.enabled)")
    args = ap.parse_args()

    cfg = load_config(PROJECT_ROOT / "config.yaml")
    mode = args.speech or {True: "on", False: "off"}.get(cfg.speech.enabled, "auto")
    exclude = cfg.evaluation.exclude
    primary = DATASETS[cfg.evaluation.primary]
    targets = get_datasets(args.datasets)
    needed = {d.name: d for d in targets}
    needed[primary.name] = primary                       # веса всегда учим на primary

    films, feats = {}, {}
    for ds in needed.values():
        films[ds.name] = [load_film(ds, v, cfg, with_speech=(mode != "off")) for v in ds.videos(exclude)]
        for f in films[ds.name]:
            feats[f.key] = build_features(f, cfg)
        print(f"[fusion] {ds.name}: {len(films[ds.name])} фильмов, "
              f"достижимых границ {sum(len(f.reachable) for f in films[ds.name])}")

    def has_speech(*names):
        return all(f.speech is not None for n in names for f in films[n])

    vis = visual_feature_names(cfg)
    methods = {"fusion": lambda tr: fit_lr(tr, feats, vis, cfg)}
    if cfg.fusion.window_methods:
        for m in METHODS:
            methods[f"win_{m}"] = (lambda mm: (lambda tr: fit_window(tr, feats, mm, cfg)))(m)

    weights = {}
    for ds in targets:
        tgt = films[ds.name]
        protocol = cfg.fusion.protocol
        if protocol == "auto":
            protocol = "lofo" if ds.name == primary.name else "calibrated"
        runnable = dict(methods)
        sp_names = [primary.name] + ([] if ds.name == primary.name else [ds.name])
        if mode != "off":
            if has_speech(*sp_names):
                runnable["fusion_speech"] = lambda tr: fit_lr(tr, feats, vis + list(SPEECH_FEATURES), cfg)
            elif mode == "on":
                raise SystemExit(f"--speech on, но нет речи у части видео {sp_names}: python src/scripts/extract_cache.py --speech")
            else:
                print(f"[fusion] {ds.name}: речи нет у всех видео ({sp_names}), fusion_speech пропущен")

        thresholds = {}
        for name, fit_fn in runnable.items():
            if protocol == "lofo":
                preds, thr = run_lofo(tgt, fit_fn)
            elif protocol == "calibrated":
                preds, thr = run_calibrated(films[primary.name], tgt, fit_fn)
            elif protocol == "transfer":
                preds, thr = run_transfer(films[primary.name], tgt, fit_fn)
            else:
                raise SystemExit(f"Неизвестный protocol: {protocol}")
            write_result(ds, name, tgt, preds)
            thresholds[name] = thr
            print(f"[fusion] {ds.name}/{name} ({protocol}): записано {len(tgt)} файлов, "
                  f"границ всего {sum(len(p) for p in preds.values())}")
            if name in ("fusion", "fusion_speech") and ds.name == primary.name:
                weights[name] = fit_fn(tgt).weights          # итоговые веса на всех фильмах (для отчёта)

        ds.results_dir.mkdir(parents=True, exist_ok=True)
        with open(ds.results_dir / "fusion_thresholds.json", "w", encoding="utf-8") as f:
            json.dump({"protocol": protocol, "thresholds": thresholds}, f, ensure_ascii=False, indent=1)
    if weights:
        primary.results_dir.mkdir(parents=True, exist_ok=True)
        with open(primary.results_dir / "fusion_weights.json", "w", encoding="utf-8") as f:
            json.dump(weights, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
