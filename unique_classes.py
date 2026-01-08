#!/usr/bin/env python3
"""
Scan all JSON annotation files and print the unique classTitle values (and counts).

This helps you verify the *exact* label names used in the dataset
(e.g., "BE" vs "be", "HGD" vs "hgd", "cancer_bbox", etc.)
"""

import os
import json
from collections import Counter

ANN_DIR = "/home/raad/ENToscope/EDD2020/EDD2020-DatasetNinja/ds0/ann"


def main():
    counter = Counter()
    total_json = 0
    total_objects = 0

    for fn in os.listdir(ANN_DIR):
        if not fn.lower().endswith(".json"):
            continue
        total_json += 1
        path = os.path.join(ANN_DIR, fn)

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            print(f"[WARN] Failed to read {fn}: {e}")
            continue

        objs = data.get("objects", [])
        total_objects += len(objs)

        for obj in objs:
            title = obj.get("classTitle")
            if title is None:
                counter["<MISSING classTitle>"] += 1
            else:
                counter[title] += 1

    print(f"Annotation dir: {ANN_DIR}")
    print(f"JSON files scanned: {total_json}")
    print(f"Total objects found: {total_objects}")
    print("\nUnique classTitle values (sorted by count desc):")

    for name, cnt in counter.most_common():
        print(f"{cnt:8d}  {name}")

    print("\nJust the unique names (one per line):")
    for name in sorted(counter.keys(), key=lambda x: str(x).lower()):
        print(name)


if __name__ == "__main__":
    main()
