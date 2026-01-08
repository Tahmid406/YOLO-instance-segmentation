#!/usr/bin/env python3
import os
import json
import base64
import zlib
import random
import shutil
from io import BytesIO
from typing import List, Tuple, Dict

from PIL import Image
import numpy as np

try:
    import cv2
    _HAS_CV2 = True
except Exception:
    _HAS_CV2 = False
    cv2 = None

try:
    from skimage import measure
    _HAS_SKIMAGE = True
except Exception:
    _HAS_SKIMAGE = False
    measure = None


# -----------------------------
# Class mapping (case-insensitive)
# -----------------------------
CLASS_MAP_RAW = {
    "be": 0,
    "polyp": 1,
    "suspicious": 2,
    "hgd": 3,
    "cancer": 4,
}
IGNORE_SUFFIX = "_bbox"  # ignore helper bbox labels like cancer_bbox

IMG_EXTS = (".bmp", ".png", ".jpg", ".jpeg")


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def strip_known_ext(name: str) -> str:
    n = name
    if n.lower().endswith(".json"):
        n = n[:-5]
    for ext in IMG_EXTS:
        if n.lower().endswith(ext):
            n = n[: -len(ext)]
            break
    return n


def decode_bitmap_png(bitmap_b64: str) -> np.ndarray:
    raw = base64.b64decode(bitmap_b64)
    try:
        png_bytes = zlib.decompress(raw)
    except zlib.error:
        png_bytes = raw
    img = Image.open(BytesIO(png_bytes)).convert("L")
    arr = np.array(img)
    return (arr > 0).astype(np.uint8) * 255


def mask_to_polygons(mask: np.ndarray, eps_ratio: float = 0.002, min_area: float = 5.0):
    polys = []
    if _HAS_CV2:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for cnt in contours:
            if len(cnt) < 6:
                continue
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            peri = cv2.arcLength(cnt, True)
            eps = eps_ratio * peri
            approx = cv2.approxPolyDP(cnt, eps, True)
            pts = approx.reshape(-1, 2).astype(np.float32)
            if pts.shape[0] >= 3:
                polys.append(pts)
        return polys

    if _HAS_SKIMAGE:
        contours = measure.find_contours(mask.astype(np.float32) / 255.0, level=0.5)
        for c in contours:
            if c.shape[0] < 6:
                continue
            pts = np.stack([c[:, 1], c[:, 0]], axis=1).astype(np.float32)
            polys.append(pts)
        return polys

    raise RuntimeError("Need opencv-python or scikit-image for contour extraction.")


def normalize_polygon(pts_xy: np.ndarray, w: int, h: int):
    pts = pts_xy.copy()
    pts[:, 0] = np.clip(pts[:, 0] / float(w), 0.0, 1.0)
    pts[:, 1] = np.clip(pts[:, 1] / float(h), 0.0, 1.0)
    return pts.reshape(-1).tolist()


def rectangle_to_polygon(exterior, w: int, h: int):
    (x1, y1), (x2, y2) = exterior
    x_min, x_max = sorted([x1, x2])
    y_min, y_max = sorted([y1, y2])
    corners = np.array([[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]], dtype=np.float32)
    return normalize_polygon(corners, w, h)


def normalize_label_name(name: str) -> str:
    """
    - lower-case
    - drop *_bbox
    - strip whitespace
    """
    if not name:
        return ""
    n = name.strip().lower()
    if n.endswith(IGNORE_SUFFIX):
        n = n[: -len(IGNORE_SUFFIX)]
    return n


def convert_json_to_yoloseg_lines(json_path: str, prefer_bitmap: bool = True) -> List[str]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    H = int(data["size"]["height"])
    W = int(data["size"]["width"])

    lines: List[str] = []

    for obj in data.get("objects", []):
        label_raw = obj.get("classTitle", "")
        label = normalize_label_name(label_raw)
        geom = (obj.get("geometryType") or "").strip().lower()

        # skip bbox helper objects
        if (label_raw or "").strip().lower().endswith(IGNORE_SUFFIX):
            continue

        if label not in CLASS_MAP_RAW:
            continue

        cls_id = CLASS_MAP_RAW[label]

        if prefer_bitmap and geom == "bitmap" and "bitmap" in obj:
            b = obj["bitmap"]
            ox, oy = map(int, b.get("origin", [0, 0]))

            small_mask = decode_bitmap_png(b["data"])
            mh, mw = small_mask.shape[:2]

            full = np.zeros((H, W), dtype=np.uint8)

            x1, y1 = max(0, ox), max(0, oy)
            x2, y2 = min(W, ox + mw), min(H, oy + mh)

            sx1, sy1 = x1 - ox, y1 - oy
            sx2, sy2 = sx1 + (x2 - x1), sy1 + (y2 - y1)

            if x2 > x1 and y2 > y1:
                full[y1:y2, x1:x2] = np.maximum(full[y1:y2, x1:x2], small_mask[sy1:sy2, sx1:sx2])

            polys = mask_to_polygons(full, eps_ratio=0.002, min_area=5.0)
            for pts in polys:
                flat = normalize_polygon(pts, W, H)
                if len(flat) >= 6:
                    lines.append(str(cls_id) + " " + " ".join(f"{v:.6f}" for v in flat))
            continue

        if geom == "rectangle" and "points" in obj and "exterior" in obj["points"]:
            flat = rectangle_to_polygon(obj["points"]["exterior"], W, H)
            lines.append(str(cls_id) + " " + " ".join(f"{v:.6f}" for v in flat))
            continue

    return lines


def index_images(img_dir: str) -> Dict[str, str]:
    m: Dict[str, str] = {}
    for fn in os.listdir(img_dir):
        if not fn.lower().endswith(IMG_EXTS):
            continue
        stem = strip_known_ext(fn)
        m[stem] = os.path.join(img_dir, fn)
    return m


def collect_pairs(ann_dir: str, img_dir: str) -> List[Tuple[str, str, str]]:
    img_map = index_images(img_dir)
    pairs: List[Tuple[str, str, str]] = []

    for fn in os.listdir(ann_dir):
        if not fn.lower().endswith(".json"):
            continue
        stem = strip_known_ext(fn)
        jp = os.path.join(ann_dir, fn)
        ip = img_map.get(stem)
        if ip is None:
            print(f"[WARN] No matching image for JSON: {fn}")
            continue
        pairs.append((stem, jp, ip))

    pairs.sort(key=lambda x: x[0])
    return pairs


def split_fixed(items: List, seed: int, ratios=(0.8, 0.1, 0.1)):
    r = random.Random(seed)
    items = items[:]
    r.shuffle(items)
    n = len(items)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    train = items[:n_train]
    val = items[n_train:n_train + n_val]
    test = items[n_train + n_val:]
    return train, val, test


def write_data_yaml(out_root: str):
    yaml_path = os.path.join(out_root, "data.yaml")
    inv = {v: k for k, v in CLASS_MAP_RAW.items()}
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
    print(f"[OK] Wrote {yaml_path}")


def build_yolo_dataset(
    ann_dir: str,
    img_dir: str,
    out_root: str,
    seed: int = 0,
    ratios=(0.8, 0.1, 0.1),
    prefer_bitmap: bool = True,
    copy_images: bool = True,
):
    pairs = collect_pairs(ann_dir, img_dir)
    if not pairs:
        raise RuntimeError("No (json, image) pairs found. Check ann_dir/img_dir.")

    # Precompute which samples are positive (have >=1 instance)
    positives, negatives = [], []
    for stem, jp, ip in pairs:
        lines = convert_json_to_yoloseg_lines(jp, prefer_bitmap=prefer_bitmap)
        if len(lines) > 0:
            positives.append((stem, jp, ip))
        else:
            negatives.append((stem, jp, ip))

    # Split positives and negatives separately so val/test always get positives
    p_train, p_val, p_test = split_fixed(positives, seed=seed, ratios=ratios)
    n_train, n_val, n_test = split_fixed(negatives, seed=seed + 1337, ratios=ratios)

    splits = {
        "train": p_train + n_train,
        "val":   p_val   + n_val,
        "test":  p_test  + n_test,
    }

    # Create dirs
    for sp in ("train", "val", "test"):
        ensure_dir(os.path.join(out_root, "images", sp))
        ensure_dir(os.path.join(out_root, "labels", sp))

    def put_file(src: str, dst: str):
        if copy_images:
            shutil.copy2(src, dst)
        else:
            if os.path.islink(dst) or os.path.exists(dst):
                os.remove(dst)
            os.symlink(src, dst)

    # Write
    empty = 0
    corrupt = 0

    for sp, items in splits.items():
        for stem, jp, ip in items:
            # Copy image, but skip corrupted ones (prevents training crash)
            try:
                with Image.open(ip) as im:
                    im.verify()
            except Exception:
                print(f"[WARN] Corrupt image skipped: {ip}")
                corrupt += 1
                continue

            img_dst = os.path.join(out_root, "images", sp, os.path.basename(ip))
            put_file(ip, img_dst)

            lines = convert_json_to_yoloseg_lines(jp, prefer_bitmap=prefer_bitmap)
            lab_dst = os.path.join(out_root, "labels", sp, f"{stem}.txt")
            with open(lab_dst, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))

            if not lines:
                empty += 1

    write_data_yaml(out_root)

    def count_pos(items):
        c = 0
        for _, jp, _ in items:
            if convert_json_to_yoloseg_lines(jp, prefer_bitmap=prefer_bitmap):
                c += 1
        return c

    print("\n=== Split summary (label-aware) ===")
    print(f"Total paired: {len(pairs)}")
    print(f"Positives: {len(positives)} | Negatives: {len(negatives)}")
    print(f"Train: {len(splits['train'])} (pos {count_pos(splits['train'])})")
    print(f"Val:   {len(splits['val'])} (pos {count_pos(splits['val'])})")
    print(f"Test:  {len(splits['test'])} (pos {count_pos(splits['test'])})")
    print(f"Empty label files written: {empty}")
    print(f"Corrupt images skipped: {corrupt}")
    print(f"\n[DONE] YOLO dataset at: {out_root}")


if __name__ == "__main__":
    ANN_DIR = "/home/raad/ENToscope/EDD2020/EDD2020-DatasetNinja/ds0/ann"
    IMG_DIR = "/home/raad/ENToscope/EDD2020/EDD2020-DatasetNinja/ds0/img"
    OUT_ROOT = "/home/raad/ENToscope/EDD2020/EDD2020-YOLO"

    build_yolo_dataset(
        ann_dir=ANN_DIR,
        img_dir=IMG_DIR,
        out_root=OUT_ROOT,
        seed=0,
        ratios=(0.8, 0.1, 0.1),
        prefer_bitmap=True,
        copy_images=True,   # set False to symlink on Linux
    )
