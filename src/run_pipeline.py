"""Весь пайплайн одной командой: от кэша сигнатур до графиков.

    python src/run_pipeline.py                        # основной эксперимент по готовому кэшу (видео не нужны)
    python src/run_pipeline.py --datasets ovsd        # один корпус
    python src/run_pipeline.py --extract --speech     # сначала создать кэш сигнатур и речи ИЗ ВИДЕО
    python src/run_pipeline.py --from-step fusion     # продолжить с шага
    python src/run_pipeline.py --list                 # показать шаги

Шаги (каждый можно запустить и отдельно, команда указана в списке):
  extract    scripts/extract_cache.py   кэш сигнатур и речи из видео (только с --extract)
  loo        scripts/cv_threshold.py    пороги старого правила методом leave-one-out
  predict    main.py                    предсказания старого правила (+ жёсткий VAD, если есть речь)
  baselines  matchs/baselines.py        allcuts, grid, random
  fusion     fusion_method/run_fusion.py  оконная оценка и слияние (+ слияние с речью, если есть речь)
  combine    histogram_method/combine.py  OR/AND
  eval       matchs/ev_all.py           таблицы, случайный baseline, доверительные интервалы
  diagnose   scripts/diagnose.py        проверки данных и метода (Pentagon, случайный baseline, жёсткие правила)
  curves     scripts/pr_curves.py       PR-кривые по всему диапазону порогов
  plots      plot_run.py                графики
Логи шагов: results/logs/<шаг>.log
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.config import load_config
from src.utils.datasets import get_datasets

LOG_DIR = ROOT / "results" / "logs"


def speech_available(datasets, exclude):
    """Речь есть у ВСЕХ видео корпуса (иначе речевые методы сравнивались бы на разных наборах)."""
    ok = {}
    for ds in datasets:
        vids = ds.videos(exclude)
        ok[ds.name] = bool(vids) and all((ds.speech_dir / f"{v}_speech.csv").exists() for v in vids)
    return ok


def build_steps(args, ds_names, speech_ok):
    ds = ["--datasets", *ds_names] if ds_names else []
    py = sys.executable
    steps = []
    if args.extract:
        extract = [py, "src/scripts/extract_cache.py", *ds] + (["--speech"] if args.speech != "off" else [])
        steps.append(("extract", extract))
    steps.append(("loo", [py, "src/scripts/cv_threshold.py", *ds]))
    use_speech = args.speech != "off" and (args.speech == "on" or any(speech_ok.values()))
    steps.append(("predict", [py, "src/main.py", *ds] + (["--speech"] if use_speech else [])))
    steps.append(("baselines", [py, "src/matchs/baselines.py", *ds]))
    steps.append(("fusion", [py, "src/fusion_method/run_fusion.py", *ds, "--speech", args.speech]))
    steps.append(("combine", [py, "src/histogram_method/combine.py", *ds]))
    steps.append(("eval", [py, "src/matchs/ev_all.py", *ds]))
    steps.append(("diagnose", [py, "src/scripts/diagnose.py", *ds]))
    steps.append(("curves", [py, "src/scripts/pr_curves.py", *ds]))
    steps.append(("plots", [py, "src/plot_run.py", *ds]))
    return steps


def run_step(name, cmd):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = LOG_DIR / f"{name}.log"
    print(f"\n{'=' * 78}\n>>> {name}: {' '.join(cmd[1:])}\n{'=' * 78}", flush=True)
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as f:
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        tail = []
        for line in p.stdout:
            f.write(line)
            tail.append(line.rstrip())
            tail = tail[-400:]
            if name in ("eval",) or line.startswith(("[", "=", "Пороги", "ИТОГО")) or "Error" in line:
                print("   " + line.rstrip(), flush=True)
        p.wait()
    print(f"<<< {name}: {'OK' if p.returncode == 0 else 'ОШИБКА'} за {time.time() - t0:.0f} с (лог: {log.relative_to(ROOT)})")
    if p.returncode != 0:
        print("\n".join(tail[-15:]))
    return p.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=None, help="ovsd rai (по умолчанию все)")
    ap.add_argument("--extract", action="store_true", help="сначала создать кэш из видео")
    ap.add_argument("--speech", choices=["auto", "on", "off"], default=None,
                    help="речевые методы; по умолчанию как в config.yaml (speech.enabled)")
    ap.add_argument("--from-step", default=None)
    ap.add_argument("--skip", nargs="+", default=[])
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    cfg = load_config(ROOT / "config.yaml")
    args.speech = args.speech or {True: "on", False: "off"}.get(cfg.speech.enabled, "auto")
    datasets = get_datasets(args.datasets)
    speech_ok = speech_available(datasets, cfg.evaluation.exclude)
    steps = build_steps(args, args.datasets, speech_ok)
    if args.list:
        for n, c in steps:
            print(f"{n:10} {' '.join(c[1:])}")
        return
    names = [n for n, _ in steps]
    if args.from_step:
        if args.from_step not in names:
            raise SystemExit(f"Нет шага {args.from_step}; есть: {names}")
        steps = steps[names.index(args.from_step):]
    steps = [s for s in steps if s[0] not in args.skip]

    print(f"Корпуса: {[d.name for d in datasets]} | речь: {speech_ok} (режим {args.speech})")
    for name, cmd in steps:
        if not run_step(name, cmd):
            raise SystemExit(f"\nПайплайн остановлен на шаге '{name}'. Исправьте ошибку и продолжите: "
                             f"python src/run_pipeline.py --from-step {name}")
    for ds in datasets:
        print(f"\nГотово: results/{ds.name}/  (plot_tol0.png, f1_tol0.png, timelines/, metrics_tol0.csv, pr_curves.png)")


if __name__ == "__main__":
    main()
