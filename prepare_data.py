"""Load images and labels from UTKFace-style filenames."""
from pathlib import Path
import re
import numpy as np
from PIL import Image

FILENAME_PATTERN = re.compile(r"^(?P<age>\\d{1,3})_(?P<gender>[01])_")

def load_utkface_dataset(data_dir, image_size=(64, 64), max_age=100):
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    images, ages, genders = [], [], []
    for image_path in root.rglob("*"):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        match = FILENAME_PATTERN.match(image_path.name)
        if not match:
            continue
        age, gender = int(match.group("age")), int(match.group("gender"))
        if age > max_age:
            continue
        try:
            with Image.open(image_path) as img:
                img = img.convert("RGB").resize(image_size)
                images.append(np.asarray(img, dtype=np.float32) / 255.0)
                ages.append(age)
                genders.append(gender)
        except (OSError, ValueError) as exc:
            print(f"Skipping {image_path}: {exc}")

    if not images:
        raise ValueError("No valid UTKFace-style images found. Check data_dir and filenames.")

    return (
        np.stack(images).astype(np.float32),
        np.asarray(ages, dtype=np.float32).reshape(-1, 1),
        np.asarray(genders, dtype=np.float32).reshape(-1, 1),
    )
