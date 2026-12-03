"""Label a folder of unlabeled images with Grounding DINO -> SAM2 and build a
YOLO-seg dataset (no seed data needed). Put images in
dataset/gate_dataset/raw_unlabeled/images and set the prompt in
Labeling/config.py (`text_prompt`).

Usage: python examples/gate_bootstrap_workflow/label_images_only.py
Afterwards run examples/model_comparison/compare_models.py --data <printed data.yaml>
"""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Labeling.config import GateSegWorkflowConfig
from examples.gate_bootstrap_workflow.gate_workflow import (
    run_grounding_dino_step, promote_dino_step,
)
from Labeling.yolo import prepare_yolo_seg_dataset


def main() -> None:
    config = GateSegWorkflowConfig()
    dino_dir = run_grounding_dino_step(config)
    print(f"DINO boxes: {dino_dir}  (check dino_out for visualizations before continuing)")
    seg_dir = promote_dino_step(config, dino_dir)
    print(f"SAM2 masks: {seg_dir}")
    data_yaml = prepare_yolo_seg_dataset(
        image_dir=config.image_dir,
        label_dir=seg_dir / "labels",
        yolo_data_dir=config.yolo_dataset_dir,
        class_names=config.class_names,
        train_ratio=config.train_ratio,
        seed=config.random_seed,
    )
    print(f"data.yaml: {data_yaml}")


if __name__ == "__main__":
    main()
