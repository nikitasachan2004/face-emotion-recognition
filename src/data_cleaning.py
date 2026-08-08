"""Dataset cleaning utilities for facial emotion recognition."""

from __future__ import annotations

import csv
import hashlib
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

from .config import CLASS_NAMES, IMAGE_SIZE, MANIFEST_PATH, REPORTS_DIR, TEST_DIR, TRAIN_DIR, VAL_DIR, ensure_directories


LOGGER = logging.getLogger(__name__)
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class CleaningRecord:
    """Represents a dataset cleaning outcome for a single image."""

    filepath: Path
    split: str
    label: str
    status: str


def configure_logging() -> None:
    """Configure module logging.

    Args:
        None.

    Returns:
        None.
    """

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def iter_image_files(root: Path) -> Iterable[Path]:
    """Yield supported image files recursively.

    Args:
        root: Directory to scan.

    Returns:
        Iterable of image file paths.
    """

    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS:
            yield path


def compute_md5(file_path: Path) -> str:
    """Compute an MD5 digest for a file.

    Args:
        file_path: Image file path.

    Returns:
        Hex digest string.
    """

    hash_md5 = hashlib.md5()
    with file_path.open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(8192), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def validate_and_fix_image(image_path: Path) -> bool:
    """Validate an image and convert it to RGB if needed.

    Args:
        image_path: Path to image file.

    Returns:
        True if the image is valid after optional conversion, else False.
    """

    try:
        with Image.open(image_path) as image:
            image.load()
            if image.size != IMAGE_SIZE:
                LOGGER.warning("Skipping %s because size %s != %s", image_path, image.size, IMAGE_SIZE)
                return False

            if image.mode != "RGB":
                try:
                    converted = image.convert("RGB")
                    converted.save(image_path)
                    LOGGER.info("Converted %s from %s to RGB", image_path, image.mode)
                except Exception as exc:  # pylint: disable=broad-except
                    LOGGER.error("Failed RGB conversion for %s: %s", image_path, exc)
                    return False
        return True
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        LOGGER.error("Corrupt or unreadable image %s: %s", image_path, exc)
        return False
    except Exception as exc:  # pylint: disable=broad-except
        LOGGER.error("Unexpected validation failure for %s: %s", image_path, exc)
        return False


def remove_file(file_path: Path) -> None:
    """Remove a file safely with logging.

    Args:
        file_path: File to remove.

    Returns:
        None.
    """

    try:
        file_path.unlink(missing_ok=True)
    except Exception as exc:  # pylint: disable=broad-except
        LOGGER.error("Failed to remove %s: %s", file_path, exc)


def clean_split(split_name: str, split_dir: Path) -> Dict[str, object]:
    """Clean a dataset split and collect summary statistics.

    Args:
        split_name: Name of the split.
        split_dir: Directory for the split.

    Returns:
        Dictionary containing records and statistics.
    """

    summary = {
        "records": [],
        "counts": Counter(),
        "corrupt_count": 0,
        "duplicate_count": 0,
    }
    hashes_seen: Dict[str, Path] = {}

    if not split_dir.exists():
        LOGGER.warning("Split directory not found: %s", split_dir)
        return summary

    image_files = list(iter_image_files(split_dir))
    for image_path in tqdm(image_files, desc=f"Cleaning {split_name}", unit="image"):
        try:
            label = image_path.parent.name
            if label not in CLASS_NAMES:
                LOGGER.warning("Skipping %s because label %s is not in config", image_path, label)
                summary["records"].append(CleaningRecord(image_path, split_name, label, "removed"))
                continue

            if not validate_and_fix_image(image_path):
                summary["corrupt_count"] += 1
                summary["records"].append(CleaningRecord(image_path, split_name, label, "removed"))
                remove_file(image_path)
                continue

            digest = compute_md5(image_path)
            if digest in hashes_seen:
                LOGGER.warning("Duplicate detected in %s: %s duplicates %s", split_name, image_path, hashes_seen[digest])
                summary["duplicate_count"] += 1
                summary["records"].append(CleaningRecord(image_path, split_name, label, "removed"))
                remove_file(image_path)
                continue

            hashes_seen[digest] = image_path
            summary["counts"][label] += 1
            summary["records"].append(CleaningRecord(image_path, split_name, label, "ok"))
        except Exception as exc:  # pylint: disable=broad-except
            LOGGER.error("Unhandled exception for %s: %s", image_path, exc)
            summary["corrupt_count"] += 1
            summary["records"].append(CleaningRecord(image_path, split_name, image_path.parent.name, "removed"))
            remove_file(image_path)

    return summary


def write_manifest(records: List[CleaningRecord]) -> None:
    """Write the cleaned manifest CSV.

    Args:
        records: Cleaning records to persist.

    Returns:
        None.
    """

    ensure_directories()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["filepath", "split", "label", "status"])
        for record in records:
            writer.writerow([record.filepath.as_posix(), record.split, record.label, record.status])
    LOGGER.info("Saved cleaned manifest to %s", MANIFEST_PATH)


def log_summary(split_summaries: Dict[str, Dict[str, object]]) -> None:
    """Log a clean summary table.

    Args:
        split_summaries: Aggregate results keyed by split.

    Returns:
        None.
    """

    header = ["Split", "Label", "Count"]
    separator = "-" * 42
    LOGGER.info(separator)
    LOGGER.info("%-10s %-15s %-10s", *header)
    LOGGER.info(separator)

    for split_name, summary in split_summaries.items():
        counts = summary["counts"]
        for label in CLASS_NAMES:
            LOGGER.info("%-10s %-15s %-10s", split_name, label, counts.get(label, 0))
        LOGGER.info(
            "%-10s %-15s %-10s",
            split_name,
            "corrupt",
            summary["corrupt_count"],
        )
        LOGGER.info(
            "%-10s %-15s %-10s",
            split_name,
            "duplicates",
            summary["duplicate_count"],
        )
        LOGGER.info(separator)


def clean_dataset() -> Dict[str, Dict[str, object]]:
    """Clean all dataset splits.

    Args:
        None.

    Returns:
        Dictionary of split summaries.
    """

    ensure_directories()
    split_map = {"train": TRAIN_DIR, "val": VAL_DIR, "test": TEST_DIR}
    split_summaries: Dict[str, Dict[str, object]] = {}
    all_records: List[CleaningRecord] = []

    for split_name, split_dir in split_map.items():
        split_summary = clean_split(split_name, split_dir)
        split_summaries[split_name] = split_summary
        all_records.extend(split_summary["records"])

    write_manifest(all_records)
    log_summary(split_summaries)
    return split_summaries


def main() -> None:
    """Entry point for command-line execution.

    Args:
        None.

    Returns:
        None.
    """

    configure_logging()
    clean_dataset()


if __name__ == "__main__":
    main()
