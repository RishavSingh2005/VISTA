# VISTA Technical & Research Report

**Project:** VISTA (Verifiable Industrial Synthetic Task Assessment)  
**Track:** Innodata AI Hackathon 2026 — Visual Problem & Model Evaluation  

---

## 1. Abstract & Research Problem
Recognizing objects in an image does not guarantee that a multimodal AI model understands spatial relationships, causal scene changes, or visual uncertainty. VISTA addresses this by procedurally generating 2D industrial warehouse scenes backed by an independent programmatic Scene Graph, producing audited visual reasoning tasks, counterfactual pairs (separating invariance from equivariance), and controlled visual degradations.

## 2. Central Research Question & Hypotheses
**Research Question:** *How reliably do multimodal AI models understand spatial relationships in controlled industrial environments, and how does their performance change under counterfactual scene modifications and visual degradation?*

- **H1 (Counterfactual Reasoning):** Models may fail to update answers under equivariant spatial edits or spuriously flip answers under invariant visual edits.
- **H2 (Visual Robustness):** Controlled degradations (blur, occlusion, clutter, noise, downscaling, brightness) reduce spatial reasoning accuracy.
- **H3 (Evidence Awareness):** Models may confidently report hidden or unobservable attributes instead of abstaining.
- **H4 (Reasoning Complexity):** Multi-condition spatial tasks produce higher error rates than single-object identification tasks.

*(These are evaluated empirically using the `main.py evaluate` pipeline; only measured outputs from executed runs should be reported as findings.)*

## 3. Methodology Summary
- **Deterministic Generation:** `np.random.default_rng(seed)` across 3 layouts (`aisle_grid`, `cross_dock`, `open_staging`) and 3 complexity tiers (`low`, `medium`, `high`).
- **Independent Ground Truth:** Computed purely via Shapely polygons and `SceneGraph` queries—never by an LLM.
- **Quality Audit:** Rejects ambiguous ties, near-aligned relative positions, invalid references, duplicates, and answer leakage.
- **Metrics:** Grounded Visual Accuracy (GVA + Wilson 95% CI), Counterfactual Consistency Score (separate Invariance Rate and Change Sensitivity + exact McNemar test), Robustness Retention per transform, Evidence/Uncertainty rates, and Image Dependence (`with_image_gva - text_only_gva`).

## 4. Limitations & Scope
- **Synthetic-to-Real Gap:** 2D top-down schematic renderings lack lighting physics, perspective distortion, and real warehouse texture complexity.
- **Static Images:** Static 2D frames cannot evaluate motion dynamics, velocity, or real-time collision risk. VISTA is strictly a research benchmark, **not** a production warehouse safety system.
- **Sample Size:** Initial benchmark runs use 20 base scenes and a bounded API evaluation subset due to hackathon rate/quota constraints.
