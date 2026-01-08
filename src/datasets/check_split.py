from pathlib import Path

root = Path("data/processed/garbage")
for split in ["train", "val", "test"]:
    print(f"\n== {split} ==")
    split_dir = root / split
    classes = sorted([d.name for d in split_dir.iterdir() if d.is_dir()])
    total = 0
    for c in classes:
        n = len(list((split_dir / c).glob("*")))
        total += n
        print(f"{c:15s} {n}")
    print("TOTAL:", total)