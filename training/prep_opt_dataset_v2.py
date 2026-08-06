import hashlib
import shutil
from pathlib import Path


# -----------------------------
# Configuration
# -----------------------------

TRASHNET_DIR = Path("training/datasets/trashnet")
GARBAGE_V2_DIR = Path("training/datasets/original")
OUTPUT_DIR = Path("training/datasets/garbage")

CLASSES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# -----------------------------
# File Hash
# -----------------------------

def calculate_hash(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        while True:
            chunk = file.read(8192)

            if not chunk:
                break

            sha256.update(chunk)

    return sha256.hexdigest()


# -----------------------------
# Validate Source Directories
# -----------------------------

if not TRASHNET_DIR.exists():
    raise FileNotFoundError(
        f"TrashNet dataset not found: {TRASHNET_DIR}"
    )

if not GARBAGE_V2_DIR.exists():
    raise FileNotFoundError(
        f"Garbage V2 dataset not found: {GARBAGE_V2_DIR}"
    )


# -----------------------------
# Rebuild Output Directory
# -----------------------------

if OUTPUT_DIR.exists():
    print("Removing previous garbage dataset...")

    shutil.rmtree(OUTPUT_DIR)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

for class_name in CLASSES:
    (OUTPUT_DIR / class_name).mkdir(
        parents=True,
        exist_ok=True
    )


# -----------------------------
# Statistics
# -----------------------------

stats = {
    class_name: {
        "trashnet": 0,
        "garbage_v2": 0,
        "duplicates": 0,
        "total": 0
    }
    for class_name in CLASSES
}

seen_hashes = set()


# -----------------------------
# Copy Dataset
# -----------------------------

def copy_dataset(source_dir, source_name):

    print(f"\nProcessing {source_name}...")

    for class_name in CLASSES:

        source_class_dir = source_dir / class_name
        output_class_dir = OUTPUT_DIR / class_name

        if not source_class_dir.exists():
            print(
                f"Warning: class '{class_name}' "
                f"not found in {source_name}"
            )
            continue

        for image_path in source_class_dir.iterdir():

            if not image_path.is_file():
                continue

            if image_path.suffix.lower() not in VALID_EXTENSIONS:
                continue

            image_hash = calculate_hash(image_path)

            # Skip exact duplicate image
            if image_hash in seen_hashes:

                stats[class_name]["duplicates"] += 1

                continue

            seen_hashes.add(image_hash)

            # Prefix filenames so source is obvious
            output_filename = (
                f"{source_name}_{image_path.name}"
            )

            output_path = (
                output_class_dir / output_filename
            )

            # Handle rare filename collision
            counter = 1

            while output_path.exists():

                output_filename = (
                    f"{source_name}_"
                    f"{image_path.stem}_"
                    f"{counter}"
                    f"{image_path.suffix}"
                )

                output_path = (
                    output_class_dir / output_filename
                )

                counter += 1

            shutil.copy2(
                image_path,
                output_path
            )

            stats[class_name][source_name] += 1
            stats[class_name]["total"] += 1


# -----------------------------
# Build Dataset
# -----------------------------

copy_dataset(
    TRASHNET_DIR,
    "trashnet"
)

copy_dataset(
    GARBAGE_V2_DIR,
    "garbage_v2"
)


# -----------------------------
# Summary
# -----------------------------

print("\n" + "=" * 70)
print(" Optimized Garbage Dataset V2")
print("=" * 70)

grand_total = 0
duplicate_total = 0

for class_name in CLASSES:

    class_stats = stats[class_name]

    grand_total += class_stats["total"]
    duplicate_total += class_stats["duplicates"]

    print(
        f"{class_name:<12} | "
        f"TrashNet: {class_stats['trashnet']:<5} | "
        f"Garbage V2: {class_stats['garbage_v2']:<5} | "
        f"Duplicates: {class_stats['duplicates']:<5} | "
        f"Total: {class_stats['total']}"
    )

print("=" * 70)

print(
    f"Duplicates removed : {duplicate_total}"
)

print(
    f"Final image count  : {grand_total}"
)

print(
    f"Output directory   : {OUTPUT_DIR}"
)

print("=" * 70)
print("Dataset preparation complete.")