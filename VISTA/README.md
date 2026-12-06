# VISTA — Verifiable Industrial Synthetic Task Assessment

> *Beyond visual recognition. Towards verifiable visual intelligence.*

VISTA is a deterministic synthetic visual benchmark and task factory for evaluating whether multimodal AI models genuinely understand spatial relationships, counterfactual changes, visual degradations, and evidence limits in controlled 2D industrial warehouse scenes.

## Architecture

1. **Procedural Warehouse Scene Generator (`vista/scene/`)**: Deterministic 2D layouts (`aisle_grid`, `cross_dock`, `open_staging`) rendered with Pillow using shared corner geometry (`get_oriented_corners`).
2. **Scene Graph & Ground Truth Engine (`vista/ground_truth/`)**: Independent Shapely/NumPy geometric engine computing distances, overlaps, zone membership, path obstructions, relative positions, and existence vs. visibility vs. property visibility.
3. **Visual Task Factory (`vista/tasks/`)**: Generates tasks across 6 reasoning categories (`object_and_attribute`, `spatial_relationships`, `distance_and_geometric`, `zone_and_path`, `multi_condition`, `visibility_and_uncertainty`) with seed-based `dev`/`eval`/`held_out` splits.
4. **Benchmark Quality Auditor (`vista/validation/`)**: Deterministically validates object references, recomputes ground truth, rejects ties/alignments/duplicates/leakage, and preserves rejection reasons.
5. **Counterfactual Scene Engine (`vista/counterfactual/`)**: Generates verified pairs separating **invariance** (brightness shifts) from **equivariance** (position swaps, object removal).
6. **Visual Robustness Engine (`vista/robustness/`)**: Applies 6 controlled degradations (Gaussian blur, brightness variation, partial occlusion, visual clutter, resolution reduction, Gaussian noise).
7. **Multi-Model Evaluation & Scientific Scoring (`vista/models/`, `vista/evaluation/`, `vista/storage/`)**: Modular `google-genai` Gemini integration + offline mock baseline, SQLite resumable cache, Wilson 95% CIs, McNemar paired tests, GVA, CCS, Robustness Retention, Evidence/Uncertainty, and Image Dependence diagnostics.
8. **Research Dashboard (`app.py`)**: Streamlit + Plotly interface for inspecting scenes, counterfactual pairs, robustness degradations, metrics, and failure cases.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set `GEMINI_API_KEY`. Never commit `.env`.

## Run Tests

```powershell
pytest -v
```

This includes `tests/test_mutations.py` -- deliberate mutation tests that
prove the test suite actually detects broken implementations (distance
scaling bugs, inverted relative-position logic, always-true overlap checks,
scoring denominator bugs, and answerability-ignoring scoring bugs).

**Verify reproducibility independently:** `python verify_reproducibility.py`
generates the same seed twice and byte-compares the output.

## Build Dataset & Run Evaluation

```powershell
# 1. Generate 20 base scenes, audited tasks, counterfactual pairs, and robustness images
python main.py build-dataset

# 2. Run offline dry-run evaluation (no API credits)
python main.py evaluate --provider mock

# 3. Run real Gemini multimodal evaluation
python main.py evaluate --provider gemini --max-tasks 20 --max-pairs 12 --max-rob 18

# 4. Launch Research Dashboard
streamlit run app.py
```

## Judging criteria evidence

See `JUDGING_CRITERIA_MAPPING.md` for an explicit map from the official
hackathon judging criteria (Implementation & Repeatability, Validity &
Validation Evidence, Task Quality & Novelty) to the real files/artifacts in this repo.
