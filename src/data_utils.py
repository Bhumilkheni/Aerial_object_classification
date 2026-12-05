from pathlib import Path
import json
import tensorflow as tf

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def inspect_dataset(data_dir):
    """Print image counts for train/valid/test and expected class folders."""
    root = Path(data_dir)
    splits = ["train", "valid", "test"]
    classes = ["bird", "drone"]
    print(f"Dataset root: {root.resolve()}")
    if not root.exists():
        raise FileNotFoundError(f"Dataset folder does not exist: {root.resolve()}")
    for split in splits:
        split_dir = root / split
        if not split_dir.exists():
            print(f"\n{split}: MISSING ({split_dir})")
            continue
        print(f"\n{split}:")
        for cls in classes:
            class_dir = split_dir / cls
            if not class_dir.exists():
                print(f"  {cls}: folder missing")
                continue
            count = sum(
                1 for p in class_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
            )
            print(f"  {cls}: {count} images")

def load_datasets(data_dir, image_size=IMG_SIZE, batch_size=BATCH_SIZE):
    """Load train/valid/test directory splits. Class indices are shared."""
    root = Path(data_dir)
    required = [root / s for s in ("train", "valid", "test")]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing split folder(s): " + ", ".join(missing) +
            f"\nExpected: {root}/train/bird, {root}/train/drone, etc."
        )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        root / "train", image_size=image_size, batch_size=batch_size,
        label_mode="int", shuffle=True, seed=42
    )
    class_names = train_ds.class_names

    valid_ds = tf.keras.utils.image_dataset_from_directory(
        root / "valid", image_size=image_size, batch_size=batch_size,
        label_mode="int", shuffle=False, class_names=class_names
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        root / "test", image_size=image_size, batch_size=batch_size,
        label_mode="int", shuffle=False, class_names=class_names
    )

    if len(class_names) != 2:
        raise ValueError(f"Expected exactly 2 classes (bird, drone), found: {class_names}")
    if set(c.lower() for c in class_names) != {"bird", "drone"}:
        raise ValueError(f"Expected class folders named bird and drone. Found: {class_names}")

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(autotune)
    valid_ds = valid_ds.prefetch(autotune)
    test_ds = test_ds.prefetch(autotune)
    return train_ds, valid_ds, test_ds, class_names

def save_class_names(class_names, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(class_names, indent=2))
