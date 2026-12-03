from __future__ import annotations

from pathlib import Path
import time
import torch
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

MODEL_CLASSES = {
    "nano": "RFDETRSegNano",
    "small": "RFDETRSegSmall",
    "medium": "RFDETRSegMedium",
    "large": "RFDETRSegLarge",
}


def get_rfdetr_model(model_name: str):
    """Initialize a pretrained RF-DETR segmentation model."""
    try:
        import rfdetr
    except ImportError as exc:
        raise ImportError(
            'RF-DETR is not installed. Run: pip install "rfdetr[train]"'
        ) from exc

    if model_name not in MODEL_CLASSES:
        raise ValueError(
            f"Unknown RF-DETR model: {model_name}. "
            f"Choose from: {', '.join(MODEL_CLASSES)}"
        )

    model_class = getattr(rfdetr, MODEL_CLASSES[model_name])
    return model_class()


def train_rfdetr_seg(
    dataset_dir: Path,
    output_dir: Path,
    model_name: str = "nano",
    epochs: int = 50,
    batch_size: int | str = "auto",
    imgsz: int = 640,
    workers: int = 0,
    device: str = "cuda",
    lr: float = 1e-4,
    seed: int = 42,
    resume: Path | None = None,
):
    """Train an RF-DETR segmentation model and return the trained model.

    RF-DETR segmentation resolutions should be divisible by 12 for nano, and 24 for small, medium and large..
    """
    block_size = 12 if model_name == "nano" else 24
    resolution = max(block_size, (imgsz // block_size) * block_size)

    if resolution != imgsz:
        print(
            f"Adjusting image size from {imgsz} to {resolution} "
            f"because RF-DETR {model_name} uses multiples of {block_size}."
        )

    model = get_rfdetr_model(model_name)

    model.train(
        dataset_dir=str(dataset_dir),
        epochs=epochs,
        batch_size=batch_size,
        resolution=resolution,
        num_workers=workers,
        device=device,
        output_dir=str(output_dir),
        lr=lr,
        seed=seed,
        resume=str(resume) if resume else None,
    )

    return model, resolution


def evaluate_rfdetr_seg(
    model,
    dataset_dir: Path,
    output_dir: Path,
    resolution: int = 636,
    batch_size: int | str = "auto",
    workers: int = 0,
    device: str = "cuda",
) -> dict:
    """Evaluate an RF-DETR segmentation model on the validation split."""
    metrics = model.evaluate(
        split="val",
        dataset_dir=str(dataset_dir),
        resolution=resolution,
        batch_size=batch_size,
        num_workers=workers,
        device=device,
        output_dir=str(output_dir),
    )

    return metrics


def extract_rfdetr_metrics(metrics: dict) -> dict:
    def get_metric(key):

        return next(
            (
                float(value)
                for name, value in metrics.items()
                if name == key
            ),
            float("nan"),
        )

    return {
        "box_mAP50": get_metric("val/mAP_50"),
        "box_mAP50_95": get_metric("val/mAP_50_95"),
        "mask_mAP50": get_metric("val/segm_mAP_50"),
        "mask_mAP50_95": get_metric("val/segm_mAP_50_95"),
        "precision": get_metric("val/precision"),
        "recall": get_metric("val/recall"),
        "F1": get_metric("val/F1"),
    }



def _draw_rfdetr_ground_truth(image, label_path: Path):
    """Draw ground-truth YOLO segmentation polygons."""
    result = image.convert("RGBA")
    overlay = Image.new("RGBA", result.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    width, height = image.size

    if not label_path.exists():
        return image.convert("RGB")

    for line in label_path.read_text().splitlines():
        values = line.split()

        if len(values) < 7:
            continue

        try:
            class_id = int(float(values[0]))
            coords = [float(v) for v in values[1:]]
        except ValueError:
            continue

        if len(coords) < 6 or len(coords) % 2:
            continue

        points = [
            (int(coords[i] * width), int(coords[i + 1] * height))
            for i in range(0, len(coords), 2)
        ]

        color = (255, 80, 80)
        draw.polygon(points, fill=(*color, 65), outline=(*color, 255))
        draw.line(points + [points[0]], fill=(*color, 255), width=3)

    return Image.alpha_composite(result, overlay).convert("RGB")


def _draw_rfdetr_predictions(image, detections, conf: float):
    """Draw predicted masks and boxes and export polygon labels."""
    result = image.convert("RGBA")
    width, height = image.size

    overlay = Image.new("RGBA", result.size, (0, 0, 0, 0))

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 18)
    except OSError:
        font = ImageFont.load_default()

    masks = detections.mask
    boxes = detections.xyxy
    confidences = detections.confidence
    class_ids = detections.class_id

    label_lines = []
    colors = [
        (255, 80, 80),
        (80, 200, 255),
        (100, 230, 120),
        (255, 190, 60),
    ]

    for index, (box, score, class_id) in enumerate(
        zip(boxes, confidences, class_ids)
    ):
        score = float(score)

        if score < conf:
            continue

        class_id = int(class_id)
        color = colors[class_id % len(colors)]

        if masks is not None and index < len(masks):
            mask = np.asarray(masks[index], dtype=bool)

            if mask.shape == (height, width):
                mask_image = Image.fromarray(
                    mask.astype(np.uint8) * 255
                )
                colored_mask = Image.new(
                    "RGBA", image.size, (*color, 90)
                )
                colored_mask.putalpha(
                    mask_image.point(lambda value: value * 90 // 255)
                )
                overlay = Image.alpha_composite(
                    overlay, colored_mask
                )

                contours, _ = cv2.findContours(
                    mask.astype(np.uint8),
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE,
                )

                if contours:
                    contour = max(contours, key=cv2.contourArea)
                    if len(contour) >= 3:
                        polygon = contour.reshape(-1, 2)
                        normalized = []

                        for x, y in polygon:
                            normalized.extend([
                                x / width,
                                y / height,
                            ])

                        label_lines.append(
                            f"{class_id} "
                            + " ".join(
                                f"{value:.6f}" for value in normalized
                            )
                            + f" {score:.6f}"
                        )

    result = Image.alpha_composite(result, overlay).convert("RGBA")
    box_draw = ImageDraw.Draw(result)

    # Draw boxes and labels after masks so they remain visible.
    for index, (box, score, class_id) in enumerate(
        zip(boxes, confidences, class_ids)
    ):

    # Draw boxes and labels after masks so they remain visible.
        for index, (box, score, class_id) in enumerate(
            zip(boxes, confidences, class_ids)
        ):
            score = float(score)
            if score < conf:
                continue

        class_id = int(class_id)
        color = colors[class_id % len(colors)]
        x1, y1, x2, y2 = [float(v) for v in box]

        box_draw.rectangle(
            (x1, y1, x2, y2), outline=color, width=3
        )

        class_names = detections.data.get("class_name")
        try:
            class_name = str(class_names[index])
        except (IndexError, TypeError):
            class_name = f"class_{class_id}"

        label = f"{class_name} {score:.2f}"
        text_box = box_draw.textbbox((x1, y1), label, font=font)
        box_draw.rectangle(text_box, fill=color)
        box_draw.text((x1, y1), label, fill=(0, 0, 0), font=font)

    return result.convert("RGB"), label_lines


def run_rfdetr_seg_inference(
    model,
    source_dir: Path,
    project_dir: Path,
    run_name: str,
    conf: float = 0.03,
) -> Path:
    """Save RF-DETR predictions, polygon labels, and GT overlays."""
    predictor = model.inference()

    image_paths = sorted(
        path for path in source_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )

    if not image_paths:
        raise RuntimeError(f"No images found in {source_dir}")

    run_dir = project_dir / run_name
    prediction_dir = run_dir / "predictions"
    ground_truth_dir = run_dir / "ground_truth"
    labels_dir = run_dir / "labels"

    for directory in (prediction_dir, ground_truth_dir, labels_dir):
        directory.mkdir(parents=True, exist_ok=True)

    gt_label_dir = source_dir.parent / "labels"

    print(f"Generating RF-DETR visualizations for {len(image_paths)} images...")

    for index, image_path in enumerate(image_paths, start=1):
        image = Image.open(image_path).convert("RGB")

        detections = predictor.predict(
            str(image_path),
            threshold=conf,
        )

        prediction, label_lines = _draw_rfdetr_predictions(
            image, detections, conf
        )

        ground_truth = _draw_rfdetr_ground_truth(
            image,
            gt_label_dir / f"{image_path.stem}.txt",
        )

        prediction.save(prediction_dir / image_path.name)
        ground_truth.save(ground_truth_dir / image_path.name)

        (labels_dir / f"{image_path.stem}.txt").write_text(
            "\n".join(label_lines)
            + ("\n" if label_lines else ""),
            encoding="utf-8",
        )

        print(f"[{index}/{len(image_paths)}] {image_path.name}")

    print(f"RF-DETR visualizations saved to: {run_dir}")

    return run_dir



def benchmark_rfdetr_seg(
    model,
    source_dir: Path,
    conf: float = 0.25,
    max_images: int = 50,
) -> float:
    """Measure average RF-DETR inference latency in milliseconds per image."""
    predictor = model.inference()

    image_paths = sorted(
        path for path in source_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )

    if not image_paths:
        print(f"No images found in {source_dir}")
        return float("nan")

    sample_paths = image_paths[:max_images]

    # Warm-up.
    for image_path in sample_paths[:3]:
        predictor.predict(str(image_path), threshold=conf)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start = time.perf_counter()

    for image_path in sample_paths:
        predictor.predict(str(image_path), threshold=conf)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    return elapsed * 1000 / len(sample_paths)
