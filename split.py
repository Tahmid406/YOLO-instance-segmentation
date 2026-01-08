#!/usr/bin/env python3
"""
Rewrite: EDD2020 DatasetNinja (JSON) -> Ultralytics YOLO-Seg dataset + 80/10/10 split

✅ What this script does
1) Reads JSONs from:  ds0/ann/*.json
2) Finds the matching image in: ds0/img/  (any of .bmp/.jpg/.jpeg/.png)
3) Converts annotations to YOLO-seg .txt (POLYGON ONLY; bbox is derived automatically)
   - Uses bitmap masks for: BE, polyp, suspicious, HGD, cancer
   - Ignores *_bbox rectangles (BE_bbox, polyp_bbox, etc.)
4) Creates YOLO dataset:
   out_root/
     images/{train,val,test}/
     labels/{train,val,test}/
     data.yaml
5) Splits 80/10/10 with a “label-aware” split so val/test are not all-background.

----------------------------------------------------------
Requirements:
  pip install pillow numpy opencv-python
(If you don't have opencv, you can install scikit-image and it will fallback.)
----------------------------------------------------------
"""

import os
import json
import base64
import zlib
import random
import shutil
from io import BytesIO
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

# Prefer OpenCV for contour extraction
try:
    import cv2
    HAS_CV2 = True
except Exception:
    cv2 = None
    HAS_CV2 = False

# Fallback to scikit-image if OpenCV not available
try:
    from skimage import measure
    HAS_SKIMAGE = True
except Exception:
    measure = None
    HAS_SKIMAGE = False


# --------------------------
# Your fixed class mapping
# --------------------------
CLASS_MAP = {
    "BE": 0,
    "polyp": 1,
    "suspicious": 2,
    "HGD": 3,
    "cancer": 4,
}
IGNORE_BBOX_LABELS = {k + "_bbox" for k in CLASS_MAP.keys()}  # e.g. cancer_bbox

IMG_EXTS = (".bmp", ".png", ".jpg", ".jpeg")


# --------------------------
# Helpers
# --------------------------
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def strip_json_and_img_ext(filename: str) -> str:
    """
    Convert:
      EDD2020_ACB0000.bmp.json -> EDD2020_ACB0000
      EDD2020_ACB0000.json     -> EDD2020_ACB0000
      EDD2020_ACB0000.jpeg     -> EDD2020_ACB0000
    """
    name = filename
    if name.lower().endswith(".json"):
        name = name[:-5]
    for ext in IMG_EXTS:
        if name.lower().endswith(ext):
            name = name[: -len(ext)]
            break
    return name


def build_image_index(img_dir: str) -> Dict[str, str]:
    """
    Map stem -> full image path.
    stem is filename without extension (e.g., EDD2020_ACB0000).
    """
    idx = {}
    for fn in os.listdir(img_dir):
        if not fn.lower().endswith(IMG_EXTS):
            continue
        stem = os.path.splitext(fn)[0]
        idx[stem] = os.path.join(img_dir, fn)
    return idx


def decode_bitmap_to_mask(bitmap_b64: str) -> np.ndarray:
    """
    DatasetNinja/Supervisely bitmap.data:
      base64 -> zlib decompress -> PNG bytes -> grayscale mask
    """
    raw = base64.b64decode(bitmap_b64)
    try:
        png_bytes = zlib.decompress(raw)
    except zlib.error:
        # some exports might already be PNG bytes
        png_bytes = raw

    img = Image.open(BytesIO(png_bytes)).convert("L")
    arr = np.array(img)
    # binarize
    mask = (arr > 0).astype(np.uint8) * 255
    return mask


def mask_to_polygons(mask_full: np.ndarray,
                     eps_ratio: float = 0.002,
                     min_area: float = 10.0) -> List[np.ndarray]:
    """
    Convert full-size binary mask (H,W) -> list of polygons (N,2) in pixel coords.
    """
    polys: List[np.ndarray] = []

    if HAS_CV2:
        contours, _ = cv2.findContours(mask_full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for cnt in contours:
            if len(cnt) < 6:
                continue
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            peri = cv2.arcLength(cnt, True)
            eps = eps_ratio * peri
            approx = cv2.approxPolyDP(cnt, eps, True)  # (M,1,2)
            pts = approx.reshape(-1, 2).astype(np.float32)
            if pts.shape[0] >= 3:
                polys.append(pts)
        return polys

    if HAS_SKIMAGE:
        # skimage contours are (row=y, col=x)
        contours = measure.find_contours(mask_full.astype(np.float32) / 255.0, level=0.5)
        for c in contours:
            if c.shape[0] < 6:
                continue
            pts = np.stack([c[:, 1], c[:, 0]], axis=1).astype(np.float32)
            polys.append(pts)
        return polys

    raise RuntimeError("Need opencv-python or scikit-image installed for contour extraction.")


def normalize_polygon(pts_xy: np.ndarray, w: int, h: int) -> List[float]:
    """
    pts_xy: (N,2) pixel coords -> flattened normalized list [x1,y1,...]
    """
    pts = pts_xy.copy()
    pts[:, 0] = np.clip(pts[:, 0] / float(w), 0.0, 1.0)
    pts[:, 1] = np.clip(pts[:, 1] / float(h), 0.0, 1.0)
    return pts.reshape(-1).tolist()


def rectangle_to_polygon(exterior, w: int, h: int) -> List[float]:
    """
    exterior: [[x1,y1],[x2,y2]] -> polygon 4 corners (normalized)
    """
    (x1, y1), (x2, y2) = exterior
    x_min, x_max = sorted([x1, x2])
    y_min, y_max = sorted([y1, y2])
    corners = np.array(
        [[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]],
        dtype=np.float32
    )
    return normalize_polygon(corners, w, h)


def json_to_yoloseg_lines(json_path: str,
                          prefer_bitmap: bool = True,
                          fallback_rectangle: bool = False) -> List[str]:
    """
    Produce YOLO-seg label lines:
      <cls> x1 y1 x2 y2 ... (normalized polygon)

    By default:
      - Uses bitmap objects for the real classes
      - Ignores *_bbox rectangles
      - Does NOT use rectangles unless fallback_rectangle=True
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    H = int(data["size"]["height"])
    W = int(data["size"]["width"])

    lines: List[str] = []

    for obj in data.get("objects", []):
        label = (obj.get("classTitle") or "").strip()
        geom = (obj.get("geometryType") or "").strip().lower()

        if not label:
            continue
        if label in IGNORE_BBOX_LABELS:
            continue
        if label not in CLASS_MAP:
            continue

        cls_id = CLASS_MAP[label]

        if prefer_bitmap and geom == "bitmap" and "bitmap" in obj:
            b = obj["bitmap"]
            ox, oy = map(int, b.get("origin", [0, 0]))
            small = decode_bitmap_to_mask(b["data"])  # (mh,mw)
            mh, mw = small.shape[:2]

            full = np.zeros((H, W), dtype=np.uint8)

            # paste (small) into (full) at origin, clipped to image boundaries
            x1, y1 = max(0, ox), max(0, oy)
            x2, y2 = min(W, ox + mw), min(H, oy + mh)
            sx1, sy1 = x1 - ox, y1 - oy
            sx2, sy2 = sx1 + (x2 - x1), sy1 + (y2 - y1)

            if x2 > x1 and y2 > y1:
                full[y1:y2, x1:x2] = np.maximum(full[y1:y2, x1:x2], small[sy1:sy2, sx1:sx2])

            polys = mask_to_polygons(full, eps_ratio=0.002, min_area=10.0)
            for pts in polys:
                flat = normalize_polygon(pts, W, H)
                if len(flat) >= 6:
                    lines.append(str(cls_id) + " " + " ".join(f"{v:.6f}" for v in flat))

            continue

        # optional fallback if you ever want to train with bbox rectangles as coarse masks
        if fallback_rectangle and geom == "rectangle" and "points" in obj and "exterior" in obj["points"]:
            flat = rectangle_to_polygon(obj["points"]["exterior"], W, H)
            lines.append(str(cls_id) + " " + " ".join(f"{v:.6f}" for v in flat))
            continue

    return lines


def verify_image_ok(img_path: str) -> bool:
    """
    Catch truncated/corrupt images early (YOLO complains otherwise).
    """
    try:
        with Image.open(img_path) as im:
            im.verify()
        return True
    except Exception:
        return False


def write_data_yaml(out_root: str) -> None:
    yaml_path = os.path.join(out_root, "data.yaml")
    inv = {v: k for k, v in CLASS_MAP.items()}
    lines = [
        f"path: {out_root}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        "names:",
    ]
    for i in range(len(inv)):
        lines.append(f"  {i}: {inv[i]}")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def split_80_10_10_label_aware(
    items: List[Tuple[str, str, str]],
    seed: int = 0,
    ratios=(0.8, 0.1, 0.1),
) -> Dict[str, List[Tuple[str, str, str]]]:
    """
    items: list of (stem, json_path, img_path)
    This split tries to ensure val/test contain some positives.

    Strategy:
      - classify each sample as positive (has >=1 label line) or negative
      - split positives 80/10/10
      - split negatives 80/10/10 (with a different seed)
      - combine per split
    """
    assert abs(sum(ratios) - 1.0) < 1e-6

    rng_pos = random.Random(seed)
    rng_neg = random.Random(seed + 1337)

    positives, negatives = [], []
    for stem, jp, ip in items:
        lines = json_to_yoloseg_lines(jp, prefer_bitmap=True, fallback_rectangle=False)
        (positives if len(lines) > 0 else negatives).append((stem, jp, ip))

    def split_list(lst, rng):
        lst = lst[:]
        rng.shuffle(lst)
        n = len(lst)
        n_train = int(n * ratios[0])
        n_val = int(n * ratios[1])
        train = lst[:n_train]
        val = lst[n_train:n_train + n_val]
        test = lst[n_train + n_val:]
        return train, val, test

    p_train, p_val, p_test = split_list(positives, rng_pos)
    n_train, n_val, n_test = split_list(negatives, rng_neg)

    splits = {
        "train": p_train + n_train,
        "val": p_val + n_val,
        "test": p_test + n_test,
    }

    # If positives are extremely small, val/test might still end up empty.
    # We'll try to move a couple positive samples from train -> val/test if needed.
    def count_pos(split_items):
        c = 0
        for _, jp, _ in split_items:
            if json_to_yoloseg_lines(jp, prefer_bitmap=True, fallback_rectangle=False):
                c += 1
        return c

    val_pos = count_pos(splits["val"])
    test_pos = count_pos(splits["test"])

    # Ensure at least 1 positive in val and test if possible
    if (val_pos == 0 or test_pos == 0) and len(p_train) > 0:
        # find positives currently in train
        train_pos = [x for x in splits["train"]
                     if json_to_yoloseg_lines(x[1], prefer_bitmap=True, fallback_rectangle=False)]
        if val_pos == 0 and train_pos:
            splits["val"].append(train_pos.pop())
            splits["train"].remove(splits["val"][-1])
        if test_pos == 0 and train_pos:
            splits["test"].append(train_pos.pop())
            splits["train"].remove(splits["test"][-1])

    return splits


def collect_pairs(ann_dir: str, img_dir: str) -> List[Tuple[str, str, str]]:
    """
    Pair each json with its corresponding image by stem.
    JSON names may be like: EDD2020_ACB0000.bmp.json
    Image names may be:     EDD2020_ACB0000.jpeg (or .bmp etc.)
    We match on stem: EDD2020_ACB0000
    """
    img_index = build_image_index(img_dir)
    pairs: List[Tuple[str, str, str]] = []

    for fn in os.listdir(ann_dir):
        if not fn.lower().endswith(".json"):
            continue
        jp = os.path.join(ann_dir, fn)
        stem = strip_json_and_img_ext(fn)

        ip = img_index.get(stem)
        if ip is None:
            # if not found, try a slower fallback: search any image whose stem matches
            # (usually not needed, but safe)
            found = None
            for ext in IMG_EXTS:
                cand = os.path.join(img_dir, stem + ext)
                if os.path.exists(cand):
                    found = cand
                    break
            ip = found

        if ip is None:
            print(f"[WARN] No matching image for JSON: {fn}")
            continue

        pairs.append((stem, jp, ip))

    pairs.sort(key=lambda x: x[0])
    return pairs


def build_yolo_dataset(
    ann_dir: str,
    img_dir: str,
    out_root: str,
    seed: int = 0,
    copy_images: bool = True,
):
    pairs = collect_pairs(ann_dir, img_dir)
    if not pairs:
        raise RuntimeError("No (json,image) pairs found. Check paths.")

    splits = split_80_10_10_label_aware(pairs, seed=seed, ratios=(0.8, 0.1, 0.1))

    # Prepare output dirs
    for sp in ("train", "val", "test"):
        ensure_dir(os.path.join(out_root, "images", sp))
        ensure_dir(os.path.join(out_root, "labels", sp))

    def put_image(src: str, dst: str):
        if copy_images:
            shutil.copy2(src, dst)
        else:
            if os.path.exists(dst) or os.path.islink(dst):
                os.remove(dst)
            os.symlink(src, dst)

    total_written = 0
    skipped_corrupt = 0
    empty_labels = 0
    matched = 0

    for sp, items in splits.items():
        for stem, jp, ip in items:
            if not verify_image_ok(ip):
                print(f"[WARN] Corrupt image skipped: {ip}")
                skipped_corrupt += 1
                continue

            # Copy/symlink image
            img_dst = os.path.join(out_root, "images", sp, os.path.basename(ip))
            put_image(ip, img_dst)

            # Write YOLO label with *same stem* as image file stem
            # IMPORTANT: YOLO matches label by image stem (without ext).
            img_stem = os.path.splitext(os.path.basename(ip))[0]
            label_dst = os.path.join(out_root, "labels", sp, img_stem + ".txt")

            lines = json_to_yoloseg_lines(jp, prefer_bitmap=True, fallback_rectangle=False)
            with open(label_dst, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))

            matched += 1
            total_written += 1
            if not lines:
                empty_labels += 1

    write_data_yaml(out_root)

    # Summary
    def count_images(split_name: str) -> int:
        d = os.path.join(out_root, "images", split_name)
        return len([f for f in os.listdir(d) if f.lower().endswith(IMG_EXTS)])

    def count_labels(split_name: str) -> int:
        d = os.path.join(out_root, "labels", split_name)
        return len([f for f in os.listdir(d) if f.lower().endswith(".txt")])

    print("\n=== DONE ===")
    print(f"Pairs found: {len(pairs)}")
    print(f"Samples written: {total_written}")
    print(f"Skipped corrupt images: {skipped_corrupt}")
    print(f"Empty label files: {empty_labels}")
    print(f"Output: {out_root}")
    print("\nSplit counts (images / labels):")
    for sp in ("train", "val", "test"):
        print(f"  {sp:5s}: {count_images(sp)} images / {count_labels(sp)} labels")


if __name__ == "__main__":
    ANN_DIR = "/home/raad/ENToscope/EDD2020/EDD2020-DatasetNinja/ds0/ann"
    IMG_DIR = "/home/raad/ENToscope/EDD2020/EDD2020-DatasetNinja/ds0/img"
    OUT_ROOT = "/home/raad/ENToscope/EDD2020/EDD2020-YOLO"

    build_yolo_dataset(
        ann_dir=ANN_DIR,
        img_dir=IMG_DIR,
        out_root=OUT_ROOT,
        seed=0,
        copy_images=True,   # set False to symlink on Linux if you want
    )
