"""
Generate a synthetic YOLO dataset of fake P&ID diagrams from template crops.

Pipeline per image:
  1. Create an off-white noisy canvas (mimics scanned paper).
  2. Pre-plan symbol positions with minimum spacing (no overlaps).
  3. Draw L-shaped "pipe" lines connecting neighboring symbol centers.
  4. Paste symbols on top.
  5. Derive tight bounding boxes from each pasted template's alpha channel.
  6. Write YOLO labels: `class_id x_center y_center w h` (normalized).

Each .png in TEMPLATES_DIR becomes a distinct class. Filenames like
"pump.png.png" are handled by stripping trailing ".png" repeatedly.

Run from project root:
    python generate_synthetic_dataset.py
"""

import os
import random
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

# -------------------- Config --------------------
TEMPLATES_DIR = "data/templates"
OUTPUT_DIR = "dataset"
NUM_TRAIN = 400
NUM_VAL = 80
IMG_SIZE = 1024
MIN_SYMBOLS = 10
MAX_SYMBOLS = 24
MIN_SCALE = 0.35
MAX_SCALE = 1.0
MAX_ROTATION_DEG = 6
MIN_SPACING = 30
PIPE_PROB = 0.7
PIPE_WIDTH_RANGE = (1, 3)
WHITE_THRESHOLD = 240
SEED = 42
# ------------------------------------------------

random.seed(SEED)
np.random.seed(SEED)


def load_templates(templates_dir: str):
    templates = {}
    paths = sorted(Path(templates_dir).glob("*.png"))
    if not paths:
        raise FileNotFoundError(
            f"No PNGs in '{templates_dir}'. Run from project root."
        )

    for idx, path in enumerate(paths):
        name = path.stem
        while name.endswith(".png"):
            name = name[:-4]

        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"[warn] could not read {path}, skipping")
            continue

        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
        elif img.shape[2] == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            alpha = np.where(gray >= WHITE_THRESHOLD, 0, 255).astype(np.uint8)
            img = cv2.merge([img[:, :, 0], img[:, :, 1], img[:, :, 2], alpha])

        templates[idx] = (name, img)

    return templates


def rotate_rgba(img: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)
    M[0, 2] += (new_w - w) / 2
    M[1, 2] += (new_h - h) / 2
    return cv2.warpAffine(
        img, M, (new_w, new_h),
        flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0),
    )


def tight_bbox_from_alpha(tpl: np.ndarray):
    alpha = tpl[:, :, 3]
    ys, xs = np.where(alpha > 0)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def paste_rgba(bg: np.ndarray, tpl: np.ndarray, x: int, y: int) -> bool:
    h, w = tpl.shape[:2]
    if y + h > bg.shape[0] or x + w > bg.shape[1] or x < 0 or y < 0:
        return False
    alpha = tpl[:, :, 3:4] / 255.0
    bg[y:y + h, x:x + w, :3] = (
        alpha * tpl[:, :, :3] + (1 - alpha) * bg[y:y + h, x:x + w, :3]
    ).astype(np.uint8)
    return True


def boxes_overlap(a, b, margin: int) -> bool:
    return not (a[2] + margin < b[0] or b[2] + margin < a[0]
                or a[3] + margin < b[1] or b[3] + margin < a[1])


def make_background(size: int) -> np.ndarray:
    base = np.random.randint(243, 256, (size, size, 3), dtype=np.uint16)
    base = np.clip(base, 0, 255).astype(np.uint8)
    if random.random() < 0.35:
        for _ in range(random.randint(1, 3)):
            y = random.randint(0, size - 1)
            shade = random.randint(215, 235)
            cv2.line(base, (0, y), (size - 1, y), (shade, shade, shade), 1)
    return base


def draw_l_pipe(canvas, p1, p2, color, thickness):
    x1, y1 = p1
    x2, y2 = p2
    if random.random() < 0.5:
        cv2.line(canvas, (x1, y1), (x2, y1), color, thickness)
        cv2.line(canvas, (x2, y1), (x2, y2), color, thickness)
    else:
        cv2.line(canvas, (x1, y1), (x1, y2), color, thickness)
        cv2.line(canvas, (x1, y2), (x2, y2), color, thickness)


def plan_placements(templates, img_size):
    target = random.randint(MIN_SYMBOLS, MAX_SYMBOLS)
    placements = []
    attempts = 0

    while len(placements) < target and attempts < 400:
        attempts += 1
        cls_id = random.choice(list(templates.keys()))
        _, tpl_src = templates[cls_id]

        scale = random.uniform(MIN_SCALE, MAX_SCALE)
        th, tw = tpl_src.shape[:2]
        new_h, new_w = max(12, int(th * scale)), max(12, int(tw * scale))
        if new_h >= img_size or new_w >= img_size:
            continue

        tpl = cv2.resize(tpl_src, (new_w, new_h), interpolation=cv2.INTER_AREA)
        angle = random.uniform(-MAX_ROTATION_DEG, MAX_ROTATION_DEG)
        tpl = rotate_rgba(tpl, angle)

        bbox = tight_bbox_from_alpha(tpl)
        if bbox is None:
            continue

        th2, tw2 = tpl.shape[:2]
        x = random.randint(0, img_size - tw2 - 1)
        y = random.randint(0, img_size - th2 - 1)

        canvas_box = (x + bbox[0], y + bbox[1], x + bbox[2], y + bbox[3])
        if any(boxes_overlap(canvas_box, p[4], MIN_SPACING) for p in placements):
            continue

        placements.append((cls_id, tpl, x, y, canvas_box))

    return placements


def generate_image(templates, img_size):
    bg = make_background(img_size)
    placements = plan_placements(templates, img_size)

    centers = [((b[0] + b[2]) // 2, (b[1] + b[3]) // 2)
               for _, _, _, _, b in placements]
    for i, c1 in enumerate(centers):
        if random.random() > PIPE_PROB or len(centers) < 2:
            continue
        nearest_j = min(
            (j for j in range(len(centers)) if j != i),
            key=lambda j: (centers[j][0] - c1[0]) ** 2 + (centers[j][1] - c1[1]) ** 2,
            default=None,
        )
        if nearest_j is None:
            continue
        c2 = centers[nearest_j]
        shade = random.randint(40, 90)
        thickness = random.randint(*PIPE_WIDTH_RANGE)
        draw_l_pipe(bg, c1, c2, (shade, shade, shade), thickness)

    labels = []
    for cls_id, tpl, x, y, canvas_box in placements:
        if not paste_rgba(bg, tpl, x, y):
            continue
        cx0, cy0, cx1, cy1 = canvas_box
        xc = (cx0 + cx1) / 2 / img_size
        yc = (cy0 + cy1) / 2 / img_size
        w = (cx1 - cx0) / img_size
        h = (cy1 - cy0) / img_size
        labels.append(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

    return bg, labels


def write_data_yaml(output_dir, class_names):
    yaml_content = (
        f"path: {os.path.abspath(output_dir)}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: {len(class_names)}\n"
        f"names: {class_names}\n"
    )
    with open(Path(output_dir) / "data.yaml", "w") as f:
        f.write(yaml_content)


def main():
    templates = load_templates(TEMPLATES_DIR)
    class_names = [templates[i][0] for i in sorted(templates.keys())]
    print(f"Loaded {len(templates)} classes:")
    for i, n in enumerate(class_names):
        print(f"  {i}: {n}")

    for split, n in [("train", NUM_TRAIN), ("val", NUM_VAL)]:
        img_dir = Path(OUTPUT_DIR) / "images" / split
        lbl_dir = Path(OUTPUT_DIR) / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for i in tqdm(range(n), desc=f"Generating {split}"):
            img, labels = generate_image(templates, IMG_SIZE)
            stem = f"{split}_{i:05d}"
            cv2.imwrite(str(img_dir / f"{stem}.png"), img)
            with open(lbl_dir / f"{stem}.txt", "w") as f:
                f.write("\n".join(labels))

    write_data_yaml(OUTPUT_DIR, class_names)
    print(f"\nDone. Dataset at ./{OUTPUT_DIR}")
    print(f"Config: ./{OUTPUT_DIR}/data.yaml")


if __name__ == "__main__":
    main()