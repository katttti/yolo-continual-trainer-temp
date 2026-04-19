import csv
from pathlib import Path

from PIL import Image, ImageDraw

from yolo_continual_trainer.data.prepare import IMAGE_SUFFIXES


def export_review_samples(processed_root: Path, output_dir: Path, sample_size: int) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(
        path for path in (processed_root / "images").rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )[:sample_size]
    review_csv = output_dir / "review.csv"

    with review_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "label", "accepted", "notes"])

        for image_path in image_paths:
            label_path = processed_root / "labels" / image_path.parent.name / f"{image_path.stem}.txt"
            image = Image.open(image_path).convert("RGB")
            draw = ImageDraw.Draw(image)
            width, height = image.size

            for raw_line in label_path.read_text(encoding="utf-8").splitlines():
                if not raw_line.strip():
                    continue
                _class_id, cx, cy, bw, bh = raw_line.split()
                box_width = float(bw) * width
                box_height = float(bh) * height
                center_x = float(cx) * width
                center_y = float(cy) * height
                x1 = center_x - box_width / 2
                y1 = center_y - box_height / 2
                x2 = center_x + box_width / 2
                y2 = center_y + box_height / 2
                draw.rectangle((x1, y1, x2, y2), outline="red", width=2)

            annotated_path = output_dir / image_path.name
            image.save(annotated_path)
            writer.writerow([annotated_path.name, label_path.name, "", ""])

    return review_csv
