import os
import shutil
import random
from pathlib import Path
import yaml

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_cfg(cfg_path: str):
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def is_img(p: Path) -> bool:
    return p.suffix.lower() in IMG_EXTS


def clean_dir(p: Path):
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)


def copy_files(files, dst_dir: Path):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for src in files:
        shutil.copy2(src, dst_dir / src.name)


def main():
    cfg = load_cfg("src/configs/config.yaml")
    seed = int(cfg["seed"])
    random.seed(seed)

    raw_dir = Path(cfg["data"]["raw_dir"])
    out_dir = Path(cfg["data"]["processed_dir"])

    split = cfg["data"]["split"]
    train_r, val_r, test_r = split["train"], split["val"], split["test"]
    assert abs(train_r + val_r + test_r - 1.0) < 1e-6, "split 比例之和必须为 1"

    # 输出目录清空重建
    clean_dir(out_dir)
    (out_dir / "train").mkdir(parents=True, exist_ok=True)
    (out_dir / "val").mkdir(parents=True, exist_ok=True)
    (out_dir / "test").mkdir(parents=True, exist_ok=True)

    # 兼容两种常见情况：
    # 1) raw_dir 下直接是各类别文件夹
    # 2) raw_dir 下有一个子目录（如 Garbage classification / images / ...）再是类别
    candidate_roots = [raw_dir]
    for sub in raw_dir.iterdir():
        if sub.is_dir():
            candidate_roots.append(sub)

    # 找到“最像类别目录”的那一层：其子目录里包含图片
    class_root = None
    best_score = -1
    for root in candidate_roots:
        subdirs = [d for d in root.iterdir() if d.is_dir()]
        score = 0
        for d in subdirs:
            imgs = [p for p in d.iterdir() if p.is_file() and is_img(p)]
            if len(imgs) > 0:
                score += 1
        if score > best_score:
            best_score = score
            class_root = root

    if class_root is None or best_score <= 0:
        raise RuntimeError(
            f"没找到类别目录结构，请检查 raw_dir={raw_dir} 是否包含 '每类一个文件夹，里面是图片' 的结构"
        )

    classes = sorted([d.name for d in class_root.iterdir() if d.is_dir()])
    print("Detected class root:", class_root)
    print("Detected classes:", classes)

    for cls in classes:
        cls_dir = class_root / cls
        imgs = [p for p in cls_dir.iterdir() if p.is_file() and is_img(p)]
        if len(imgs) < 5:
            print(f"[Warn] 类别 {cls} 图片太少：{len(imgs)}")
            continue

        random.shuffle(imgs)
        n = len(imgs)
        n_train = int(n * train_r)
        n_val = int(n * val_r)
        n_test = n - n_train - n_val

        train_files = imgs[:n_train]
        val_files = imgs[n_train:n_train + n_val]
        test_files = imgs[n_train + n_val:]

        copy_files(train_files, out_dir / "train" / cls)
        copy_files(val_files, out_dir / "val" / cls)
        copy_files(test_files, out_dir / "test" / cls)

        print(f"{cls}: train={len(train_files)} val={len(val_files)} test={len(test_files)}")

    print("Done. Output:", out_dir)


if __name__ == "__main__":
    main()