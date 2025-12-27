import os
import shutil
import random
from collections import defaultdict
from pathlib import Path

# ================= CONFIG =================
PROJECT_ROOT = Path(__file__).parent.parent
SOURCE_IMG_DIR = PROJECT_ROOT / "data" / "processed" / "images"
SOURCE_XML_DIR = PROJECT_ROOT / "data" / "processed" / "Annotations"

OUT_DIR = PROJECT_ROOT / "data" / "splits"

TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

SEED = 42
# =========================================

random.seed(SEED)

splits = ["train", "val", "test"]
for split in splits:
    os.makedirs(OUT_DIR / split / "images", exist_ok=True)
    os.makedirs(OUT_DIR / split / "Annotations", exist_ok=True)

stats = defaultdict(lambda: {"train": 0, "val": 0, "test": 0})

classes = os.listdir(SOURCE_IMG_DIR)

for cls in classes:
    img_dir = SOURCE_IMG_DIR / cls
    xml_dir = SOURCE_XML_DIR / cls

    images = sorted([f for f in os.listdir(img_dir) if f.endswith(".jpg")])
    random.shuffle(images)

    n = len(images)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    train_imgs = images[:n_train]
    val_imgs = images[n_train:n_train + n_val]
    test_imgs = images[n_train + n_val:]

    split_map = {
        "train": train_imgs,
        "val": val_imgs,
        "test": test_imgs
    }

    for split, files in split_map.items():
        for fname in files:
            src_img = img_dir / fname
            src_xml = xml_dir / fname.replace(".jpg", ".xml")

            dst_img = OUT_DIR / split / "images" / fname
            dst_xml = OUT_DIR / split / "Annotations" / fname.replace(".jpg", ".xml")

            shutil.copy(src_img, dst_img)
            shutil.copy(src_xml, dst_xml)

            stats[cls][split] += 1

# ===== Print class distribution =====
print("\n📊 Class Distribution (REAL DATA ONLY)")
for cls, s in stats.items():
    total = sum(s.values())
    print(f"{cls:20s} | Train: {s['train']:3d} | Val: {s['val']:3d} | Test: {s['test']:3d} | Total: {total}")
