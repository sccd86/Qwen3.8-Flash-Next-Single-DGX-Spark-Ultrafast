"""Stage the frozen OCR inputs outside the repository."""
import argparse
import hashlib
import io
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont


PARQUET_SHA256 = "51c65f1788faff392abe2a0b55b023eb23e9be551c509138eaa3a832514224e7"
RECEIPT_FIELDS = {
    "total": ("total", "total_price"),
    "subtotal": ("sub_total", "subtotal_price"),
    "tax": ("sub_total", "tax_price"),
}
PAGE_FIELDS = ("reference", "batch", "invoice date", "device serial", "amount")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def receipt_inputs(path, output):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != PARQUET_SHA256:
            raise ValueError("CORD test parquet does not match the pinned input")
    parquet = pq.ParquetFile(path)
    assert parquet.metadata.num_rows == 100
    candidates = []
    for batch in parquet.iter_batches(batch_size=5):
        for row in batch.to_pylist():
            image = row["image"]["bytes"]
            with Image.open(io.BytesIO(image)) as source:
                size, mime = source.size, source.get_format_mimetype()
            annotation = row["ground_truth"]
            fields = json.loads(annotation)["gt_parse"]
            gold = {key: fields.get(group, {}).get(field) for key, (group, field) in RECEIPT_FIELDS.items()}
            candidates.append((image, mime, size, annotation, gold))
    # Repeated amount labels have no single string answer. Select receipts with scalar fields.
    eligible = [
        idx for idx, (_, _, _, _, gold) in enumerate(candidates)
        if isinstance(gold["total"], str) and all(value is None or isinstance(value, str) for value in gold.values())
    ]
    random.Random(20261129).shuffle(eligible)
    large = [i for i in eligible if candidates[i][2][0] * candidates[i][2][1] > 1024**2]
    large_set = set(large)
    small = [i for i in eligible if i not in large_set]
    # Sample both size groups so pages that are unchanged by the cap serve as controls.
    selected = large[:20] + small[:20]
    selected += [i for i in eligible if i not in selected][:40 - len(selected)]
    if len(selected) != 40:
        raise ValueError("need 40 labeled receipts")
    for idx in sorted(selected):
        image, mime, size, annotation, gold = candidates[idx]
        name = f"cord-test-{idx:03d}"
        extension = {"image/jpeg": ".jpg", "image/png": ".png"}[mime]
        image_path = output / (name + extension)
        image_path.write_bytes(image)
        yield {
            "id": name, "kind": "receipt", "image": image_path.name, "mime": mime,
            "width": size[0], "height": size[1], "gold": gold,
            "image_sha256": digest(image), "annotation_sha256": digest(annotation.encode()),
        }


def synthetic_inputs(font_file, output):
    rng = random.Random(200060708)
    width, height = (round(mm / 25.4 * 200) for mm in (210, 297))
    fonts = {pt: ImageFont.truetype(str(font_file), round(pt * 200 / 72)) for pt in (6, 7, 8, 12)}
    for index in range(10):
        name = f"a4-{index + 1:02d}"
        image = Image.new("RGB", (width, height), "#ffffff")
        draw = ImageDraw.Draw(image)
        draw.text((120, 125), "Equipment service report", fill="#151515", font=fonts[12])
        draw.line((120, 195, width - 120, 195), fill="#303030", width=2)
        gold = {
            "reference": f"QX-{rng.randrange(10**7):07d}",
            "batch": f"{rng.randrange(10**12):012d}",
            "invoice date": f"2026-{rng.randrange(1, 13):02d}-{rng.randrange(1, 29):02d}",
            "device serial": f"SN-{rng.randrange(10**13):013d}",
            "amount": f"{rng.randrange(10, 9999)}.{rng.randrange(100):02d}",
        }
        rows = (4, 13, 24, 36, 49)
        for row in range(55):
            y = 236 + 34 * row
            font = fonts[6 + (index + row) % 3]
            if row in rows:
                key = PAGE_FIELDS[rows.index(row)]
                text = f"{key.upper():<20} {gold[key]}"
            else:
                record = f"{rng.randrange(10**9):09d}"
                text = f"Line {row + 1:02d}   Part {record}   Visual inspection completed and recorded in service log."
            draw.text((120 + (row % 3) * 84, y), text, fill="#202020", font=font)
        path = output / (name + ".png")
        image.save(path, dpi=(200, 200))
        yield {
            "id": name, "kind": "a4", "image": path.name, "mime": "image/png",
            "width": width, "height": height, "gold": gold,
            "image_sha256": digest(path.read_bytes()),
            "font_sha256": digest(font_file.read_bytes()),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("font", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(mode=0o700)
    cases = [*receipt_inputs(args.parquet, args.output), *synthetic_inputs(args.font, args.output)]
    write_json(args.output / "cases.json", cases)
    fields = {"id", "image_sha256", "annotation_sha256", "font_sha256"}
    write_json(args.output / "identities.json", [{k: case[k] for k in fields & case.keys()} for case in cases])
    receipts = [case for case in cases if case["kind"] == "receipt"]
    print(f"Prepared {len(receipts)} receipts and {len(cases) - len(receipts)} A4 pages.")
    print(f"{sum(case['width'] * case['height'] > 1024**2 for case in receipts)} receipts exceed 1 MiPx.")


if __name__ == "__main__":
    main()
