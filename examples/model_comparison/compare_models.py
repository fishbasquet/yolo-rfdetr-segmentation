
"""Train and compare YOLO-seg and RF-DETR-seg models.

Examples:
    python examples/model_comparison/compare_models.py
    python examples/model_comparison/compare_models.py --models yolov8n-seg.pt rfdetr-nano
    python examples/model_comparison/compare_models.py --models yolov8n-seg.pt yolo11s-seg.pt rfdetr-nano rfdetr-small --epochs 100 --batch 2
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path
import sys
from datetime import datetime
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Labeling.config import GateSegWorkflowConfig
from Labeling.common import create_yolo_yaml, resolve_device
from Labeling.yolo import train_yolo_seg
from Labeling.rfdetr import (
    train_rfdetr_seg,
    evaluate_rfdetr_seg,
    extract_rfdetr_metrics,
    benchmark_rfdetr_seg,
    run_rfdetr_seg_inference,
)


def benchmark_yolo(model, image_dir: Path, device: str, conf: float) -> float:
    """Measure average YOLO inference latency in milliseconds per image."""
    import torch

    image_paths = sorted(
        path for path in image_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )

    if not image_paths:
        print(f"No images found in {image_dir}")
        return float("nan")

    sample_paths = image_paths[:50]

    def synchronize():
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()

    # Warm-up.
    for path in sample_paths[:3]:
        model.predict(
            source=str(path),
            conf=conf,
            device=device,
            verbose=False,
        )

    synchronize()
    start = time.perf_counter()

    for path in sample_paths:
        model.predict(
            source=str(path),
            conf=conf,
            device=device,
            verbose=False,
        )

    synchronize()
    elapsed = time.perf_counter() - start

    return elapsed * 1000 / len(sample_paths)


def write_result(csv_path: Path, header: list, row: list) -> None:
    """Append one experiment result to the comparison CSV."""
    new_file = not csv_path.exists()

    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)

        if new_file:
            writer.writerow(header)

        writer.writerow(row)


def main() -> None:
    cfg = GateSegWorkflowConfig()

    parser = argparse.ArgumentParser(
        description="Compare YOLO-seg and RF-DETR-seg models."
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=cfg.yolo_dataset_dir,
        help="Dataset directory or existing YOLO data.yaml file.",
    )

    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "yolov8n-seg.pt",
            "yolov8s-seg.pt",
            "yolov8m-seg.pt",
            "yolo11n-seg.pt",
            "yolo11s-seg.pt",
            "yolo11m-seg.pt",
            "yolo26n-seg.pt",
            "yolo26s-seg.pt",
            "yolo26m-seg.pt",
            "rfdetr-nano",
            "rfdetr-small",
            "rfdetr-medium",
            "rfdetr-large",
        ],
        help="Model names. Use YOLO .pt names or rfdetr-nano/small/medium/large.",
    )

    parser.add_argument("--epochs", type=int, default=cfg.train_epochs)
    parser.add_argument("--batch", default=str(cfg.train_batch_size))
    parser.add_argument("--imgsz", type=int, default=cfg.train_imgsz)
    parser.add_argument("--workers", type=int, default=cfg.train_workers)
    parser.add_argument(
    "--resume-rfdetr",
    type=Path,
    default=None,
    help="Path to an RF-DETR Lightning checkpoint to resume.",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append results to an existing comparison CSV.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Reuse an existing run ID when appending results.",
    )
    parser.add_argument(
        "--device",
        default=cfg.train_device or cfg.device,
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Save RF-DETR prediction and ground-truth visualization images.",
    )

    args = parser.parse_args()
    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")

    device = resolve_device(args.device)
    batch_size = args.batch

    # Accept either a dataset directory or a data.yaml file.
    if args.data.is_file():
        dataset_dir = args.data.parent
    else:
        dataset_dir = args.data

    if not dataset_dir.exists():
        raise SystemExit(f"Dataset directory does not exist: {dataset_dir}")

    train_images = dataset_dir / "train" / "images"
    val_images = dataset_dir / "valid" / "images"

    if not train_images.is_dir() or not val_images.is_dir():
        raise SystemExit(
            "Expected YOLO dataset structure with "
            "train/images and valid/images directories."
        )

    # Create a YAML with the current dataset's absolute path.
    output_root = REPO_ROOT / "model_comparison_out"
    output_root.mkdir(parents=True, exist_ok=True)

    yolo_yaml = output_root / "comparison_data.yaml"

    create_yolo_yaml(
        dataset_dir,
        yolo_yaml,
        cfg.class_names,
        task="segment",
    )

    csv_path = output_root / "model_comparison.csv"

    header = [
	"run_id",
        "framework",
        "model",
        "epochs",
        "resolution",
        "box_mAP50",
        "box_mAP50_95",
        "mask_mAP50",
        "mask_mAP50_95",
        "precision",
        "recall",
        "F1",
        "inference_ms",
    ]

    print("=" * 70)
    print("UNIFIED SEGMENTATION MODEL COMPARISON")
    print("=" * 70)
    print(f"Dataset:   {dataset_dir}")
    print(f"Device:    {device}")
    print(f"Epochs:    {args.epochs}")
    print(f"Batch:     {batch_size}")
    print(f"Image size:{args.imgsz}")
    print(f"Models:    {', '.join(args.models)}")
    print(f"Results:   {csv_path}")
    print("=" * 70)

    if args.append:
        if not csv_path.exists():
            raise SystemExit(f"Cannot append: CSV does not exist: {csv_path}")
        if not args.run_id:
            raise SystemExit("Use --run-id when appending to an existing CSV.")
    else:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)

    for model_name in args.models:
        print("\n" + "=" * 70)
        print(f"STARTING MODEL: {model_name}")
        print("=" * 70)

        if model_name.startswith("rfdetr-"):
            # -------------------------------------------------
            # RF-DETR SEGMENTATION
            # -------------------------------------------------
            family = "RF-DETR"
            variant = model_name.removeprefix("rfdetr-")

            if variant not in {"nano", "small", "medium", "large"}:
                raise ValueError(f"Unknown RF-DETR model: {model_name}")

            if args.resume_rfdetr:
                run_dir = args.resume_rfdetr.parent
            else:
                run_name = f"{model_name}_{args.epochs}ep_{run_id}"
                run_dir = REPO_ROOT / "rfdetr_train_out" / run_name

            model, resolution = train_rfdetr_seg(
                dataset_dir=dataset_dir,
                output_dir=run_dir,
                model_name=variant,
                epochs=args.epochs,
                batch_size=(
                    int(batch_size) if batch_size.isdigit() else batch_size
                ),
                imgsz=args.imgsz,
                workers=args.workers,
                device=device,
                seed=cfg.random_seed,
                resume=args.resume_rfdetr,
            )

            metrics = evaluate_rfdetr_seg(
                model=model,
                dataset_dir=dataset_dir,
                output_dir=run_dir / "evaluation",
                resolution=resolution,
                batch_size=(
                    int(batch_size) if batch_size.isdigit() else batch_size
                ),
                workers=args.workers,
                device=device,
            )

            print("\nRF-DETR evaluation metrics:")
            for key, value in metrics.items():
                print(f"  {key}: {value}")

            extracted = extract_rfdetr_metrics(metrics)

            inference_ms = benchmark_rfdetr_seg(
                model=model,
                source_dir=val_images,
                conf=cfg.inference_conf,
            )

            if args.visualize:
                print("\nGenerating RF-DETR visualizations...")
                output_dir = run_rfdetr_seg_inference(
                    model=model,
                    source_dir=val_images,
                    project_dir=REPO_ROOT / "model_comparison_out" / "predictions",
                    run_name=model_name,
                    conf=cfg.inference_conf,
                )
                print(f"  Visualizations saved to: {output_dir}")

            row = [
                run_id,
                family,
                model_name,
                args.epochs,
                resolution,
                extracted["box_mAP50"],
                extracted["box_mAP50_95"],
                extracted["mask_mAP50"],
                extracted["mask_mAP50_95"],
                extracted["precision"],
                extracted["recall"],
                extracted["F1"],
                inference_ms,
            ]

            del model

        else:
            # -------------------------------------------------
            # YOLO SEGMENTATION
            # -------------------------------------------------
            family = "YOLO"

            if not model_name.endswith("-seg.pt"):
                raise ValueError(
                    f"Expected a YOLO segmentation model ending in "
                    f"'-seg.pt', got: {model_name}"
                )

            if not batch_size.isdigit():
                raise ValueError(
                    "YOLO requires a numeric batch size. "
                    "Use --batch 2 rather than --batch auto."
                )

            run_name = f"{Path(model_name).stem}_{args.epochs}ep_{run_id}"

            best_weights = train_yolo_seg(
                data_yaml=yolo_yaml,
                project_dir=cfg.yolo_project_dir,
                run_name=run_name,
                epochs=args.epochs,
                imgsz=args.imgsz,
                batch_size=int(batch_size),
                workers=args.workers,
                device=device,
                seed=cfg.random_seed,
                base_model=model_name,
            )

            if not best_weights.exists():
                raise FileNotFoundError(
                    f"YOLO best checkpoint was not found: {best_weights}"
                )

            from ultralytics import YOLO

            model = YOLO(str(best_weights))

            validation = model.val(
                data=str(yolo_yaml),
                imgsz=args.imgsz,
                project=str(cfg.yolo_project_dir),
                name=run_name + "_val",
                exist_ok=True,
                device=device,
            )

            box_map50 = validation.box.map50
            box_map5095 = validation.box.map
            mask_map50 = validation.seg.map50
            mask_map5095 = validation.seg.map

            precision = validation.seg.mp
            recall = validation.seg.mr

            if precision + recall > 0:
                f1 = 2 * precision * recall / (precision + recall)
            else:
                f1 = 0.0

            inference_ms = benchmark_yolo(
                model=model,
                image_dir=val_images,
                device=device,
                conf=cfg.inference_conf,
            )

            row = [
		        run_id,
                family,
                model_name,
                args.epochs,
                args.imgsz,
                box_map50,
                box_map5095,
                mask_map50,
                mask_map5095,
                precision,
                recall,
                f1,
                inference_ms,
            ]

            del model

        write_result(csv_path, header, row)

        print(f"  Box mAP50:        {row[5]:.4f}")
        print(f"  Box mAP50-95:     {row[6]:.4f}")
        print(f"  Mask mAP50:       {row[7]:.4f}")
        print(f"  Mask mAP50-95:    {row[8]:.4f}")
        print(f"  Precision:        {row[9]:.4f}")
        print(f"  Recall:           {row[10]:.4f}")
        print(f"  F1:               {row[11]:.4f}")
        print(f"  Inference:        {row[12]:.2f} ms/image")

    print("\n" + "=" * 70)
    print("ALL MODEL EXPERIMENTS COMPLETED")
    print(f"Comparison CSV: {csv_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
