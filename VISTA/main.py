"""VISTA CLI entrypoint: build reproducible datasets and run model evaluations."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from PIL import Image

from vista.counterfactual.pair_generator import CounterfactualPair, CounterfactualPairGenerator
from vista.evaluation.runner import EvaluationRunner
from vista.models.api import GeminiVisionModel
from vista.models.local import MockVisionModel
from vista.robustness.transforms import (
    RobustnessRecord,
    RobustnessTransformType,
    create_robustness_record,
)
from vista.scene.generator import WarehouseSceneGenerator, load_scene, save_scene
from vista.scene.objects import ComplexityLevel, WarehouseLayout, WarehouseScene
from vista.scene.renderer import WarehouseRenderer
from vista.storage.database import VistaDatabase
from vista.storage.exporter import export_results_bundle
from vista.storage.figures import export_research_figures
from vista.tasks.factory import VisualTaskFactory
from vista.tasks.templates import VisualTask
from vista.validation.auditor import BenchmarkQualityAuditor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("vista")

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CONFIG_PATH = ROOT / "configs" / "experiments.json"


def build_dataset(num_scenes: int | None = None) -> dict[str, int]:
    """Generate base scenes, audit tasks, build counterfactuals & robustness images."""
    exp_cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    n_scenes = num_scenes or int(exp_cfg.get("num_base_scenes", 20))
    seed_start = int(exp_cfg.get("base_seed_start", 100))
    layouts = [WarehouseLayout(l) for l in exp_cfg["layouts"]]
    complexities = [ComplexityLevel(c) for c in exp_cfg["complexities"]]
    transforms = [RobustnessTransformType(t) for t in exp_cfg["robustness_transforms"]]

    gen = WarehouseSceneGenerator()
    renderer = WarehouseRenderer()
    factory = VisualTaskFactory()
    auditor = BenchmarkQualityAuditor()
    cf_gen = CounterfactualPairGenerator()

    scenes_by_id: dict[str, WarehouseScene] = {}
    images_by_scene_id: dict[str, Image.Image] = {}
    candidate_tasks: list[VisualTask] = []

    scenes_dir = DATA_DIR / "scenes"
    images_dir = DATA_DIR / "images"
    tasks_dir = DATA_DIR / "tasks"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)
    tasks_dir.mkdir(parents=True, exist_ok=True)

    for i in range(n_scenes):
        seed = seed_start + i
        layout = layouts[i % len(layouts)]
        comp = complexities[(i // len(layouts)) % len(complexities)]
        scene = gen.generate(seed=seed, layout=layout, complexity=comp)
        scenes_by_id[scene.scene_id] = scene
        save_scene(scene, scenes_dir / f"{scene.scene_id}.json")

        img = renderer.render(scene, output_path=images_dir / f"{scene.scene_id}.png")
        images_by_scene_id[scene.scene_id] = img

        candidate_tasks.extend(factory.generate_tasks(scene))

    audit_report = auditor.audit_batch(candidate_tasks, scenes_by_id)
    valid_tasks = audit_report.valid_tasks

    (tasks_dir / "valid_tasks.json").write_text(
        json.dumps([t.model_dump() for t in valid_tasks], indent=2), encoding="utf-8"
    )
    (tasks_dir / "rejected_tasks.json").write_text(
        json.dumps(
            {
                "total_rejected": audit_report.total_rejected,
                "rejection_counts": audit_report.rejection_counts,
                "rejected_results": [r.model_dump() for r in audit_report.rejected_results],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Counterfactual pairs
    all_pairs: list[CounterfactualPair] = []
    tasks_by_scene: dict[str, list[VisualTask]] = {}
    for t in valid_tasks:
        tasks_by_scene.setdefault(t.scene_id, []).append(t)

    for scene_id, s_tasks in tasks_by_scene.items():
        pairs, mod_scenes = cf_gen.generate_pairs(scenes_by_id[scene_id], s_tasks)
        all_pairs.extend(pairs)
        for mod_id, mod_scene in mod_scenes.items():
            save_scene(mod_scene, scenes_dir / f"{mod_id}.json")
            renderer.render(mod_scene, output_path=images_dir / f"{mod_id}.png")

    (tasks_dir / "counterfactual_pairs.json").write_text(
        json.dumps([p.model_dump() for p in all_pairs], indent=2), encoding="utf-8"
    )

    # Visual robustness dataset (sample up to max_robustness_tasks_per_transform clean tasks)
    max_rob = int(exp_cfg.get("max_robustness_tasks_per_transform", 8))
    answerable_tasks = [t for t in valid_tasks if t.answerable][:max_rob]
    rob_records: list[RobustnessRecord] = []
    rob_dir = images_dir / "robustness"
    for idx, task in enumerate(answerable_tasks):
        base_img = images_by_scene_id[task.scene_id]
        for ttype in transforms:
            rec, _ = create_robustness_record(
                task=task,
                image=base_img,
                transform_type=ttype,
                seed=task.seed + idx,
                output_path=rob_dir / f"{task.task_id}__{ttype.value}.png",
            )
            rob_records.append(rec)

    (tasks_dir / "robustness_records.json").write_text(
        json.dumps([r.model_dump() for r in rob_records], indent=2), encoding="utf-8"
    )

    summary = {
        "base_scenes": len(scenes_by_id),
        "candidate_tasks": audit_report.total_candidates,
        "valid_tasks": audit_report.total_passed,
        "rejected_tasks": audit_report.total_rejected,
        "counterfactual_pairs": len(all_pairs),
        "robustness_items": len(rob_records),
    }
    logger.info("Dataset build complete: %s", summary)
    return summary


def run_evaluation(
    provider: str = "mock",
    model_name: str | None = None,
    max_tasks: int = 30,
    max_pairs: int = 16,
    max_rob: int = 24,
) -> dict[str, object]:
    """Run model evaluation over generated tasks, counterfactuals, and robustness items."""
    tasks_dir = DATA_DIR / "tasks"
    images_dir = DATA_DIR / "images"
    results_dir = DATA_DIR / "results"

    valid_tasks = [
        VisualTask.model_validate(item)
        for item in json.loads((tasks_dir / "valid_tasks.json").read_text(encoding="utf-8"))
    ][:max_tasks]
    pairs = [
        CounterfactualPair.model_validate(item)
        for item in json.loads((tasks_dir / "counterfactual_pairs.json").read_text(encoding="utf-8"))
    ][:max_pairs]
    rob_records = [
        RobustnessRecord.model_validate(item)
        for item in json.loads((tasks_dir / "robustness_records.json").read_text(encoding="utf-8"))
    ][:max_rob]

    # Load required images lazily
    needed_scenes = {t.scene_id for t in valid_tasks}
    for p in pairs:
        needed_scenes.add(p.original_scene_id)
        needed_scenes.add(p.modified_scene_id)

    images_by_scene_id: dict[str, Image.Image] = {}
    for sid in needed_scenes:
        img_path = images_dir / f"{sid}.png"
        if img_path.exists():
            images_by_scene_id[sid] = Image.open(img_path).convert("RGB")

    tasks_by_id = {t.task_id: t for t in valid_tasks}
    # Ensure original tasks for robustness items are available
    all_valid_map = {
        t["task_id"]: VisualTask.model_validate(t)
        for t in json.loads((tasks_dir / "valid_tasks.json").read_text(encoding="utf-8"))
    }
    rob_items: list[tuple[VisualTask, RobustnessRecord, Image.Image]] = []
    for rec in rob_records:
        orig_task = tasks_by_id.get(rec.original_task_id) or all_valid_map.get(rec.original_task_id)
        if orig_task and rec.image_path and Path(rec.image_path).exists():
            rob_items.append((orig_task, rec, Image.open(rec.image_path).convert("RGB")))

    if provider == "gemini":
        model = GeminiVisionModel(model_name=model_name)
    elif provider == "mock":
        model = MockVisionModel(model_name=model_name or "mock-baseline-v1")
    else:
        raise ValueError(f"Unsupported provider: {provider}")

    db = VistaDatabase(results_dir / "vista_results.db")
    runner = EvaluationRunner(model=model, db=db)
    result = runner.run_suite(
        tasks=valid_tasks,
        images_by_scene_id=images_by_scene_id,
        pairs=pairs,
        robustness_items=rob_items,
        run_text_only_diagnostic=True,
    )

    all_outcomes = (
        result["clean_outcomes"]
        + result["robustness_outcomes"]
        + result["text_only_outcomes"]
    )
    exported = export_results_bundle(
        output_dir=results_dir,
        model_name=model.model_name,
        metrics=result["metrics"],
        outcomes=all_outcomes,
    )
    export_research_figures(
        output_dir=ROOT / "reports" / "figures",
        model_name=model.model_name,
        metrics=result["metrics"],
    )
    logger.info("Evaluation complete for %s. Exported: %s", model.model_name, exported)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="VISTA Benchmark & Task Factory CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    build_p = sub.add_parser("build-dataset", help="Generate scenes, tasks, counterfactuals, and robustness images")
    build_p.add_argument("--num-scenes", type=int, default=None, help="Override number of base scenes")

    eval_p = sub.add_parser("evaluate", help="Evaluate a multimodal model on the VISTA benchmark")
    eval_p.add_argument("--provider", choices=["gemini", "mock"], default="mock")
    eval_p.add_argument("--model-name", type=str, default=None)
    eval_p.add_argument("--max-tasks", type=int, default=30)
    eval_p.add_argument("--max-pairs", type=int, default=16)
    eval_p.add_argument("--max-rob", type=int, default=24)

    args = parser.parse_args()
    if args.command == "build-dataset":
        summary = build_dataset(num_scenes=args.num_scenes)
        print(json.dumps(summary, indent=2))
    elif args.command == "evaluate":
        res = run_evaluation(
            provider=args.provider,
            model_name=args.model_name,
            max_tasks=args.max_tasks,
            max_pairs=args.max_pairs,
            max_rob=args.max_rob,
        )
        print(json.dumps(res["metrics"], indent=2))


if __name__ == "__main__":
    main()
