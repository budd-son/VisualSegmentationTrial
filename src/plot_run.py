import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils.plotter import ScenePlotter

plotter = ScenePlotter(ROOT_DIR / "data")
results_dir = ROOT_DIR / "results"
results_dir.mkdir(exist_ok=True)

plotter.plot(
    tol_shots=0, tol_sec=0.0, reach_tol_sec=1.0,
    label="strict: 0 shot tolerance",
    save_path=results_dir / "plot_tol0.png",
)
plotter.plot(
    tol_shots=None, tol_sec=3.0, reach_tol_sec=3.0,
    label="secondary: ±3 seconds",
    save_path=results_dir / "plot_tol3sec.png",
)
