from pathlib import Path
import numpy as np
import shutil

root = Path("data/raw/noise")

train_dir = root / "train"
test_dir = root / "test"

dirs = sorted([
    d for d in root.iterdir()
    if d.is_dir() and d.name not in ("train", "test")
])

rng = np.random.default_rng(42)
rng.shuffle(dirs)

split = int(len(dirs) * 0.8)

train_dir.mkdir(exist_ok=True)
test_dir.mkdir(exist_ok=True)

for directory in dirs[:split]:
    shutil.move(str(directory), str(train_dir / directory.name))

for directory in dirs[split:]:
    shutil.move(str(directory), str(test_dir / directory.name))

print(f"Training directories: {split}")
print(f"Testing directories: {len(dirs) - split}")