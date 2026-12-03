
"""Train and evaluate RF-DETR segmentation variants on the gate dataset.

Usage:
    python examples/model_comparison/compare_rfdetr.py
    python examples/model_comparison/compare_rfdetr.py --models nano small --epochs 100 --batch auto
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import time


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Labeling.config import GateSegWorkflowConfig


MODEL_CLASSES = {
    "nano": "RFDETRSegNano",
    "small": "RFDETRSegSmall",
    "medium": "RFDETRSegMedium",
    "large": "RFDETRSegLarge",
}


def main() -> None:
    cfg = GateSegWorkflowConfig()

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data",
        type=Path,
        default=cfg.yolo_dataset_dir,
        help="YOLO segmentation dataset directory",
    )
    ap.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_CLASSES.keys(),
        default=["nano"],
    )
    ap.add_argument("--epochs", type=int, default=cfg.train_epochs)
    ap.add_argument("--batch", default="auto")
    ap.add_argument("--imgsz", type=int, default=cfg.train_imgsz)
    ap.add_argument("--workers", type=int, default=cfg.train_workers)
    ap.add_argument("--device", default=cfg.train_device or cfg.device or "cuda")
    args = ap.parse_args()

    try:
        import rfdetr
    except ImportError as exc:
        raise SystemExit(
            'RF-DETR is not installed. Run: pip install "rfdetr[train]"'
        ) from exc

    # RF-DETR Seg Nano requires resolutions divisible by 12.
    # Round the requested image size to the nearest valid resolution.
    resolution = max(12, round(args.imgsz / 12) * 12)

    if resolution != args.imgsz:
        print(
            f"Adjusting image size from {args.imgsz} to {resolution} "
            "because RF-DETR Seg Nano uses multiples of 12."
        )

    output_root = REPO_ROOT / "rfdetr_train_out"
    output_root.mkdir(parents=True, exist_ok=True)

    csv_path = output_root / "model_comparison.csv"

    header = [
        "model",
        "epochs",
        "resolution",
        "mask_mAP50",
        "mask_mAP50-95",
        "F1",
        "inference_ms",
    ]

    new_file = not csv_path.exists()

    for model_name in args.models:
        class_name = MODEL_CLASSES[model_name]
        model_class = getattr(rfdetr, class_name)

        run_name = f"rfdetr_seg_{model_name}_{args.epochs}ep"
        run_dir = output_root / run_name

        print("\n" + "=" * 65)
        print(f"Training {class_name}")
        print(f"Dataset: {args.data}")
        print(f"Epochs: {args.epochs}")
        print(f"Batch size: {args.batch}")
        print(f"Resolution: {resolution}")
        print("=" * 65)

        # Initialize pretrained RF-DETR segmentation model.
        model = model_class()

        # Train.
        model.train(
            dataset_dir=str(args.data),
            epochs=args.epochs,
            batch_size=(
                int(args.batch) if args.batch.isdigit() else args.batch
            ),
            resolution=resolution,
            num_workers=args.workers,
            device=args.device,
            output_dir=str(run_dir),
            lr=1e-4,
        )

        print(f"\nTraining complete: {run_dir}")

        # Evaluate using RF-DETR's native COCO evaluation.
        print("\nEvaluating validation split...")

        metrics = model.evaluate(
            split="val",
            dataset_dir=str(args.data),
            resolution=resolution,
            batch_size=(
                int(args.batch) if args.batch.isdigit() else args.batch
            ),
            num_workers=args.workers,
            device=args.device,
            output_dir=str(run_dir / "evaluation"),
        )

        print("\nReturned metrics:")
        for key, value in metrics.items():
            print(f"  {key}: {value}")

        # Extract the primary segmentation metrics.
        # Exact metric keys depend on the installed RF-DETR version.
        map50 = next(
            (
                value for key, value in metrics.items()
                if "mAP_50" in key and "95" not in key
                and "segm" in key.lower()
            ),
            float("nan"),
        )

        map5095 = next(
            (
                value for key, value in metrics.items()
                if "mAP_50_95" in key and "segm" in key.lower()
            ),
            float("nan"),
        )

        f1 = next(
            (
                value for key, value in metrics.items()
                if key.endswith("/F1")
            ),
            float("nan"),
        )

        # Measure inference latency separately from validation.
        # This measures model.predict() on individual validation images.
        from PIL import Image

        val_dir = args.data / "valid" / "images"
        image_paths = sorted(
            path for path in val_dir.iterdir()
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )

        inference_ms = float("nan")

        predictor = model.inference()

        if image_paths:
            sample_paths = image_paths[:min(50, len(image_paths))]

            # Warm-up.
            for path in sample_paths[:3]:
                predictor.predict(str(path), threshold=0.25)

            start = time.perf_counter()

            for path in sample_paths:
                predictor.predict(str(path), threshold=0.25)

            elapsed = time.perf_counter() - start
            inference_ms = elapsed * 1000 / len(sample_paths)
            del predictor

        row = [
            f"rfdetr-seg-{model_name}",
            args.epochs,
            resolution,
            map50,
            map5095,
            f1,
            inference_ms,
        ]

        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)

            if new_file:
                writer.writerow(header)
                new_file = False

            writer.writerow(row)

        print(f"\n{class_name} results:")
        print(f"  Mask mAP50:    {map50:.4f}")
        print(f"  Mask mAP50-95: {map5095:.4f}")
        print(f"  F1:            {f1:.4f}")
        print(f"  Inference:     {inference_ms:.2f} ms/image")
        print(f"  Results CSV:   {csv_path}")


if __name__ == "__main__":
    main()
