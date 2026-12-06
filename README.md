# Root Cause Analysis of Profitability Erosion in Retail Sales: A Random Forest Discount Guardrail for Loss-Making Order Lines

Final Individual Project: Research Through Data Visualisation (FDA, NEU). Technique: Family C, Random Forest + Feature Importance.

## Research questions
1. **Root cause.** Where does profit erosion come from: which combinations of discount level, product sub-category and region concentrate the losses, and which factors are most strongly associated with loss-making order lines?
2. **Prediction and decision.** How accurately can a Random Forest flag loss-making order lines before they are sold, compared with simpler baselines, and can its output be turned into a short, testable discount rule (a guardrail) that recovers profit on unseen data (2017)?

Scope note: the Superstore file has no returns data, so product returns are not analysed.

## Data
Superstore sales data (Kaggle "Superstore Dataset"), 9,994 order lines, 2014-2017: `data/raw/superstore.csv`
Source: https://www.kaggle.com/datasets/jacopoferretti/superstore-dataset (download date: Nov. 30,2026)

## Reproduce
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py            # ~3 min, seed 42, runs S01-S17 in order
python run_all.py 6 7        # optional: run chosen stages only (earlier stages must have run once)
```
Outputs: `outputs/figures` (PNG+PDF), `outputs/tables` (CSV), `docs/PROBLEM_FLOW.md` (auto-generated problem chain), `powerbi/*.csv`.

## The four visualisation parts required by the course -> where they are
| Required part | Stages | Figures |
|---|---|---|
| Data profiling and preparation | S01 | 00 (profile), 00b (preparation flow) |
| EDA | S02-S04, S14 | 01-05, 20 |
| Technique diagram / architecture | S16 | 18, 19 (RF explained), 23 (architecture), 21 (surrogate tree) |
| Results, findings, model validation | S05-S13, S15 | 06-17, 22 |

## The project as a chain of problems (each stage answers one problem and raises the next)
| Stage | Problem it answers |
|---|---|
| S01 | Can the data answer the RQs? (profiling, preparation) |
| S02 | What is a loss and how big is it? |
| S03 | Which factors go with loss? |
| S04 | Why does discount cause loss (mechanism)? |
| S05 | How to evaluate without leakage? |
| S06 | Which model predicts loss best? |
| S07 | Are the differences real? (bootstrap CI) |
| S08 | How much depends on Discount? |
| S09 | What about new products (cold-start)? |
| S10 | What matters, and a risk screening matrix |
| S11 | Where does the model fail? |
| S12 | What is a threshold worth in USD? |
| S13 | Does it hold in the next year? |
| S14 | Where is the money leaking (Pareto map)? |
| S15 | Can the forest become a short rule (surrogate tree, guardrail) that works on 2017? |
| S16 | Concept figures for newcomers (framework, architecture, RF explained) |
| S17 | Export for Power BI, write the problem flow |

## Other files
| Path | Role |
|---|---|
| `src/config.py` | Paths, seed, feature groups, colours |
| `src/data_prep.py` | Cleaning, label `Loss`, derived features |
| `src/ml.py` | Models, grouped CV, metrics, `MarginLookup` rule |
| `src/story.py` | Records Problem -> Approach -> Finding -> Next problem |
| `src/diagram.py`, `src/viz_style.py` | Diagram helper, shared figure style |
| `data/processed/` | Clean data and out-of-fold predictions |
| `powerbi/` | Star-schema tables (+ place your `.pbix` here) |
| `docs/` | Vietnamese guide, 10-minute plan, paper outline, proposal text, auto-generated problem flow |
| `paper/`, `slides/` | Paper and defence slides |

## Method summary
- Label: `Loss = 1` if Profit < 0 (unit = order line).
- Inputs known at planning time only (Discount = planned discount). Profit, ProfitMargin, ListMargin are never in X (leakage; see S05).
- Order lines of one order share a fold (StratifiedGroupKFold by Order ID); cold-start uses Product ID groups; temporal check trains on 2014-2016, tests on 2017.
- Metrics: ROC-AUC, PR-AUC, F1, precision, recall, Brier, calibration. Importance: permutation importance on held-out folds.
- Random Forest: 300 trees, `min_samples_leaf=3`, not tuned, no class weighting (keeps probabilities calibrated).
- Importance and rules show predictive association, not causation. USD values assume flagged lines are not sold and ignore demand effects.

## Dependencies
Python 3.11+; pandas, numpy, scikit-learn, matplotlib (see `requirements.txt`).
