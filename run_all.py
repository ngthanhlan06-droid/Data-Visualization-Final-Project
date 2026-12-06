"""Chạy toàn bộ pipeline theo đúng chuỗi vấn đề.
   python run_all.py            # chạy S01-S17
   python run_all.py 6 7        # chỉ chạy một số stage (cần đã chạy các stage trước nó)"""
import sys
import importlib
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "stages"))
import story

STAGES = ["s01_data_understanding", "s02_define_loss", "s03_explore_drivers", "s04_mechanism",
          "s05_validation_design", "s06_model_comparison", "s07_significance", "s08_discount_dependence",
          "s09_cold_start", "s10_explain_and_screen", "s11_error_analysis", "s12_decision_value",
          "s13_temporal_check", "s14_root_cause_concentration", "s15_guardrail_rules",
          "s16_concept_figures", "s17_export_and_report"]

if __name__ == "__main__":
    pick = [int(a) for a in sys.argv[1:]] or list(range(1, len(STAGES) + 1))
    if pick == list(range(1, len(STAGES) + 1)):
        story.reset()
    for i in pick:
        importlib.import_module(STAGES[i - 1]).run()
    print("\nDONE. Xem docs/PROBLEM_FLOW.md, outputs/figures, outputs/tables, powerbi/")
