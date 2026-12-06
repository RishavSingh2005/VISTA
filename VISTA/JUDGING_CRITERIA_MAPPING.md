# VISTA — Judging Criteria Evidence Map

This maps VISTA's actual repository contents to the **three official
judging criteria** named in the Innodata AI Hackathon requirements
document: **Implementation & Repeatability**, **Validity & Validation
Evidence**, and **Task Quality & Novelty**. Every item below points at a
real file or a real, already-generated artifact in this repository — none
of it is aspirational.

---

## 1. Implementation & Repeatability

> *"Judges will execute submissions in a standardized Docker environment.
> Automated pipeline reliability takes precedence over manual output
> corrections."*

| Evidence | Where |
|---|---|
| One-command dataset build | `python main.py build-dataset` (`main.py`) |
| One-command evaluation (offline, no API credits) | `python main.py evaluate --provider mock` |
| One-command evaluation (real Gemini) | `python main.py evaluate --provider gemini` |
| Deterministic generation, seeded | `np.random.default_rng(seed)` in `vista/scene/generator.py` — same seed, same layout, same complexity ⇒ byte-identical scene |
| Already-generated, real dataset checked into this package | `data/scenes/` (20 base scenes × layout × complexity), `data/images/` (including 56 robustness-transformed variants), `data/tasks/valid_tasks.json` (178 tasks), `data/tasks/counterfactual_pairs.json` (175 pairs) |
| Resumable evaluation (no wasted API spend on reruns) | `vista/storage/database.py` — SQLite cache keyed on `(model_name, task_id, condition)`, checked before every model call |
| Reproducible config | `configs/experiments.json` records `num_base_scenes`, `base_seed_start`, `layouts`, `complexities`, transform list |
| `requirements.txt` with pinned minimum versions | `requirements.txt` |
| `.env.example` with placeholder-only secrets | `.env.example` (added) |

**To independently verify repeatability**, run the same build twice and diff the scene JSON files — they must be byte-identical for the same seed:

```powershell
python main.py build-dataset
Copy-Item -Recurse data\scenes data\scenes_run1
python main.py build-dataset
Compare-Object (Get-Content data\scenes\scene_aisle_grid_low_100.json) (Get-Content data\scenes_run1\scene_aisle_grid_low_100.json)
# Expected: no differences printed
```

## 2. Validity & Validation Evidence

> *"Measured by strict adherence to the validation matrix and test suite
> integrity."*

| Evidence | Where |
|---|---|
| Ground truth computed independently of any model | `vista/ground_truth/` — Shapely polygon geometry, never an LLM call |
| Deterministic quality auditor with preserved rejection reasons | `vista/validation/` + `data/tasks/rejected_tasks.json` (2 real rejected tasks, with `rejection_counts` by reason) |
| Unit test suite | `tests/test_scene.py`, `test_geometry.py`, `test_visibility.py`, `test_counterfactual.py`, `test_validation.py`, `test_scoring.py` |
| Headless UI tests (every dashboard page) | `tests/test_app.py` — uses Streamlit's own `AppTest` framework |
| **Mutation tests** (tests actually catch broken code) | `tests/test_mutations.py` — 5 deliberate mutations (distance scaling, relative-position sign flip, overlap always-true, GVA denominator bug, answerability-ignoring scoring bug), each asserted to diverge from ground truth |
| Paired statistical tests for counterfactual results | `vista/evaluation/statistics.py` — Wilson 95% CI, exact McNemar test (`vista/evaluation/scoring.py::compute_ccs`) |
| Separate, never-collapsed metrics | `compute_benchmark_metrics()` returns `clean_gva`, `counterfactual_ccs` (invariance ≠ equivariance), `robustness` (per-transform), `evidence_uncertainty`, `image_dependence` — five distinct dictionaries, never averaged into one score |
| Real (if mock) evaluation run with computed metrics | `data/results/mock-baseline-v1_metrics.json`, `_outcomes.csv`, `_failures.csv` — honestly labeled "mock," 0% accuracy everywhere, proving the pipeline computes and exports metrics correctly end-to-end |

**Run the test suite** (including mutation tests):
```powershell
pytest -v
```

**Honest gap, stated plainly:** no run against a real multimodal model
(Gemini or otherwise) exists in this package yet — only the offline mock
baseline. Running `python main.py evaluate --provider gemini` with a real
`GEMINI_API_KEY` produces real results and is the single highest-value
next step before a live demo.

## 3. Task Quality & Novelty

> *"Evaluation of feature realisticness, requirement clarity, and
> meaningful task variation."*

| Evidence | Where |
|---|---|
| 6 distinct reasoning categories | `vista/tasks/templates.py` — `object_and_attribute`, `spatial_relationships`, `distance_and_geometric`, `zone_and_path`, `multi_condition`, `visibility_and_uncertainty` |
| 3 difficulty tiers | `easy` / `medium` / `hard`, visible in `data/tasks/valid_tasks.json` |
| 4 distinct scene layouts, not 1 reused template | `aisle_grid`, `cross_dock`, `open_staging` + variations across 20 base scenes |
| Counterfactual task variation, verified not assumed | `vista/counterfactual/pair_generator.py` — a pair is only kept if the ground-truth answer actually changed (equivariance) or actually stayed the same (invariance), checked against the scene graph, never asserted |
| Leakage/duplicate/shortcut detection | `vista/validation/` rejects `ambiguous_spatial_alignment`, `unanswerable_standard_task`, `ambiguous_nearest_tie` (real rejection reasons in `data/tasks/rejected_tasks.json`) |
| Dev/eval/held-out splits by scene seed (not per-question) | reduces near-duplicate leakage between splits, per the project's own design documented in `README.md` |

---

## What this document is NOT

This is not a self-assigned score. It is a map from the official criteria
to concrete, inspectable evidence so a judge does not have to hunt through
the repository to find it. Where evidence is incomplete (real model
evaluation), that is stated explicitly above rather than implied to exist.
