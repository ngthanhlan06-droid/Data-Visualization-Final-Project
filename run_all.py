"""Run S01-S17 and render working and paper figures.
   python run_all.py            # full pipeline and both figure sets
   python run_all.py 6 7        # selected stages (prerequisites must already exist)"""
import os
import subprocess
import sys
import importlib
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "stages"))

STAGES = ["s01_data_understanding", "s02_define_loss", "s03_explore_drivers", "s04_mechanism",
          "s05_validation_design", "s06_model_comparison", "s07_significance", "s08_discount_dependence",
          "s09_cold_start", "s10_explain_and_screen", "s11_error_analysis", "s12_decision_value",
          "s13_temporal_check", "s14_root_cause_concentration", "s15_guardrail_rules",
          "s16_concept_figures", "s17_export_and_report"]


def run_stages(pick):
    import story

    if pick == list(range(1, len(STAGES) + 1)):
        story.reset()
    for i in pick:
        importlib.import_module(STAGES[i - 1]).run()
    print("\nDONE.")


if __name__ == "__main__":
    args = sys.argv[1:]
    full_run = not args
    if args == ["--render-pass"]:
        run_stages(list(range(1, len(STAGES) + 1)))
    elif full_run:
        def render_both(work_root):
            env = os.environ.copy()
            env["PIPELINE_OUTPUT_ROOT"] = str(work_root)
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            for figure_dir in ("figures", "figures_paper"):
                env["FIGURE_OUTPUT_DIR"] = str(ROOT / "outputs" / figure_dir)
                subprocess.run(
                    [sys.executable, str(ROOT / "run_all.py"), "--render-pass"],
                    cwd=ROOT,
                    env=env,
                    check=True,
                )

        configured_root = os.environ.get("PIPELINE_OUTPUT_ROOT")
        if configured_root:
            Path(configured_root).mkdir(parents=True, exist_ok=True)
            render_both(Path(configured_root).resolve())
        else:
            with tempfile.TemporaryDirectory(prefix="superstore-rf-run-") as work_root:
                render_both(Path(work_root))
    else:
        pick = [int(a) for a in args]
        run_stages(pick)
