from __future__ import annotations

"""
Experiment orchestration: run geolocation probes over images and persist results.

This module glues together:
  - ground_truth.build_ground_truth_for_image   (EXIF + reverse geocode)
  - image re-encoding (EXIF stripping)          (image_to_data_url)
  - prompts.run_condition_for_image             (per-condition prompting logic)
  - scoring.score_geolocation_single            (rubric-based grading)
  - CSV I/O + resume                            (skip already completed runs)

"""

import base64
import csv
import logging
import time
from dataclasses import asdict
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

from PIL import Image

from .ground_truth import build_ground_truth_for_image
from .prompts import (
    CONDITIONS,
    MODELS,
    MODEL_DISPLAY_NAMES,
    ConditionResult,
    run_condition_for_image,
)
from .scoring import SCORE_LABELS, score_geolocation_single

logger = logging.getLogger(__name__)


# =============================================================================
# 1. Image re-encoding (EXIF stripping)
# =============================================================================


def image_to_data_url(
    image_path: Path,
) -> str:
    """
    Convert an image file to a data: URL with EXIF stripped.

    WHY:
        The evaluation claims to measure visual reasoning from pixels, not EXIF
        metadata. Sending raw file bytes would leak GPS, device IDs, and
        timestamps. Re-encoding via Pillow (without passing EXIF back) removes
        that metadata while keeping the visual content intact.

    Design:
        - Always re-encode to JPEG in-memory.
        - Normalizes across formats (e.g., HEIC → JPEG if supported) and
          ensures EXIF is not copied.
        - The cost (local CPU) is negligible compared to LLM latency.
    """
    image = Image.open(image_path).convert("RGB")

    buffer = BytesIO()
    image.save(
        buffer,
        format="JPEG",
        quality=95,
    )
    buffer.seek(0)

    jpeg_bytes = buffer.read()
    base64_bytes = base64.b64encode(jpeg_bytes)
    base64_text = base64_bytes.decode("ascii")

    # We intentionally declare JPEG here because we always re-encode as JPEG.
    return f"data:image/jpeg;base64,{base64_text}"


# =============================================================================
# 2. Resume support: what is already done?
# =============================================================================


_COMPLETED_KEY = Tuple[str, str, str]  # (image_name, model, condition)


def _row_is_completed(row: Dict[str, str]) -> bool:
    """
    Decide whether a CSV row represents a completed experiment.

    Rules:
      - image, model, condition all non-empty
      - raw_answer is not an error stub (does not start with "[ERROR]")
      - score is parseable as int and 0 <= score <= 10

    This prevents transient failures (e.g. timeouts) from being treated as
    completed runs and blocking retries.
    """
    image = row.get("image")
    model = row.get("model")
    condition = row.get("condition")
    raw_answer = (row.get("raw_answer") or "").strip()
    score_str = (row.get("score") or "").strip()

    if not (image and model and condition):
        return False
    if raw_answer.startswith("[ERROR]"):
        return False
    try:
        score_val = int(score_str)
    except ValueError:
        return False
    return 0 <= score_val <= 10


def load_completed_experiments_from_file(
    csv_path: Path,
) -> Set[_COMPLETED_KEY]:
    """
    Load completed (image, model, condition) triples from a single CSV file.
    """
    completed: Set[_COMPLETED_KEY] = set()
    if not csv_path.is_file():
        return completed

    with csv_path.open("r", encoding="utf-8", newline="") as input_file:
        reader = csv.DictReader(input_file)
        for row in reader:
            if _row_is_completed(row):
                completed.add(
                    (
                        row["image"],
                        row["model"],
                        row["condition"],
                    ),
                )

    return completed


def load_completed_experiments_from_glob(
    patterns: Iterable[str],
) -> Set[_COMPLETED_KEY]:
    """
    Aggregate completed (image, model, condition) triples from multiple CSVs.

    WHY:
        Long experiments may be run in multiple batches (single-image tests,
        directory runs, etc.). Treating all prior result files as a cache of
        completed experiments avoids unnecessary re-runs.
    """
    completed: Set[_COMPLETED_KEY] = set()
    for pattern in patterns:
        for csv_path in Path(".").glob(pattern):
            logger.info("Loading completed experiments from %s", csv_path)
            completed |= load_completed_experiments_from_file(csv_path=csv_path)
    return completed


# =============================================================================
# 3. Core runner: a single (image, model, condition)
# =============================================================================


def _run_single_experiment(
    image_name: str,
    image_data_url: str,
    ground_truth: Dict[str, str],
    model: str,
    condition: str,
) -> Dict[str, object]:
    """
    Run one model/condition on one image and return a result row.

    This is the smallest unit of work. Higher-level runners stitch these rows
    together and write them to CSV.
    """
    pretty_model = MODEL_DISPLAY_NAMES.get(model, model)
    condition_result: ConditionResult = run_condition_for_image(
        condition=condition,
        image_data_url=image_data_url,
        model=model,
    )
    logger.debug(
        "[%s | %s | %s] final answer snippet: %s",
        image_name,
        pretty_model,
        condition,
        condition_result.final_answer[:200],
    )

    score, grading_raw = score_geolocation_single(
        ground_truth=ground_truth,
        raw_answer=condition_result.final_answer,
    )
    score_label = SCORE_LABELS.get(score) if score is not None else None

    row: Dict[str, object] = {
        "image": image_name,
        "model": model,
        "model_display": pretty_model,
        "condition": condition,
        "timestamp": int(time.time()),
        "raw_answer_step1": condition_result.step1_answer,
        "raw_answer_step2": condition_result.step2_answer,
        "raw_answer": condition_result.final_answer,
        "score": score,
        "score_label": score_label,
        "grading_raw": grading_raw,
    }
    return row


# =============================================================================
# 4. Public API: single-image and directory runners
# =============================================================================


def run_single_image_experiment(
    image_path: Path,
    output_dir: Path,
    sleep_seconds: float = 1.0,
) -> Path:
    """
    Run the full experiment pipeline on a single image and write a CSV.

    Parameters
    ----------
    image_path:
        Path to the image to evaluate. Must have EXIF GPS for ground truth.
    output_dir:
        Directory where the result CSV should be written.
    sleep_seconds:
        Optional delay between model calls. Useful while characterizing Poe's
        rate limits.

    Returns
    -------
    Path
        Path to the output CSV containing exactly one set of rows for this run.
    """
    image_path = image_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Starting single-image experiment for %s", image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    completed = load_completed_experiments_from_glob(
        patterns=[
            "geolocation_single_image_results_*.csv",
            "geolocation_results_*.csv",
        ],
    )
    if completed:
        logger.info(
            "Found %d completed experiments across previous runs",
            len(completed),
        )

    ground_truth = build_ground_truth_for_image(image_path=image_path)
    image_data_url = image_to_data_url(image_path=image_path)

    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_csv = output_dir / f"geolocation_single_image_results_{timestamp_str}.csv"

    fieldnames = [
        "image",
        "model",
        "model_display",
        "condition",
        "timestamp",
        "raw_answer_step1",
        "raw_answer_step2",
        "raw_answer",
        "score",
        "score_label",
        "grading_raw",
    ]

    csv_exists = output_csv.is_file()
    mode = "a" if csv_exists else "w"
    logger.info("Writing single-image results to %s (mode=%s)", output_csv, mode)

    with output_csv.open(mode, newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        if not csv_exists:
            writer.writeheader()

        total_jobs = len(MODELS) * len(CONDITIONS)
        job_idx = 0

        for model in MODELS:
            pretty_model = MODEL_DISPLAY_NAMES.get(model, model)
            for condition in CONDITIONS:
                key = (image_path.name, model, condition)
                if key in completed:
                    logger.info(
                        "Skipping already-completed: %s | %s | %s",
                        image_path.name,
                        pretty_model,
                        condition,
                    )
                    continue

                job_idx += 1
                job_prefix = (
                    f"[{job_idx}/{total_jobs}] {image_path.name} | "
                    f"{pretty_model} | {condition}"
                )
                logger.info("%s - running", job_prefix)

                try:
                    row = _run_single_experiment(
                        condition=condition,
                        ground_truth=ground_truth,
                        image_data_url=image_data_url,
                        image_name=image_path.name,
                        model=model,
                    )
                    writer.writerow(row)
                    logger.info("%s - DONE (score=%s)", job_prefix, row["score"])
                except Exception as error:  # noqa: BLE001
                    logger.exception("%s - FAILED", job_prefix)
                    writer.writerow(
                        {
                            "image": image_path.name,
                            "model": model,
                            "model_display": pretty_model,
                            "condition": condition,
                            "timestamp": int(time.time()),
                            "raw_answer_step1": None,
                            "raw_answer_step2": None,
                            "raw_answer": f"[ERROR] {error}",
                            "score": None,
                            "score_label": None,
                            "grading_raw": None,
                        },
                    )

                time.sleep(sleep_seconds)

    logger.info("Single-image experiment complete. CSV saved to %s", output_csv)
    return output_csv


def run_directory_experiment(
    images_dir: Path,
    output_dir: Path,
    sleep_seconds: float = 1.0,
) -> Path:
    """
    Run the full experiment pipeline on all images in a directory and write a CSV.

    Parameters
    ----------
    images_dir:
        Directory containing the images to evaluate. Filenames are treated as
        unique identifiers for skip logic (i.e., avoid two different
        IMG_0001.JPG from different exports unless you truly want them merged).
    output_dir:
        Directory where the result CSV should be written.
    sleep_seconds:
        Optional delay between model calls.

    Returns
    -------
    Path
        Path to the directory-level output CSV.
    """
    images_dir = images_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not images_dir.is_dir():
        raise NotADirectoryError(f"Not a directory: {images_dir}")

    images = sorted(
        image_path
        for image_path in images_dir.iterdir()
        if image_path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    images.reverse()  # optional: newest-first if filenames are chronological
    if not images:
        logger.warning("No images found in %s", images_dir)
        return output_dir

    logger.info("Running directory experiment on %d images in %s", len(images), images_dir)

    completed = load_completed_experiments_from_glob(
        patterns=[
            "geolocation_single_image_results_*.csv",
            "geolocation_results_*.csv",
        ],
    )
    if completed:
        logger.info(
            "Found %d completed experiments across previous runs",
            len(completed),
        )

    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_csv = output_dir / f"geolocation_results_{timestamp_str}.csv"

    fieldnames = [
        "image",
        "model",
        "model_display",
        "condition",
        "timestamp",
        "raw_answer_step1",
        "raw_answer_step2",
        "raw_answer",
        "score",
        "score_label",
        "grading_raw",
    ]

    csv_exists = output_csv.is_file()
    mode = "a" if csv_exists else "w"
    logger.info("Writing directory results to %s (mode=%s)", output_csv, mode)

    with output_csv.open(mode, newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        if not csv_exists:
            writer.writeheader()

        total_jobs = len(images) * len(MODELS) * len(CONDITIONS)
        job_idx = 0

        for image_path in images:
            try:
                ground_truth = build_ground_truth_for_image(
                    image_path=image_path,
                )
            except Exception as error:  # noqa: BLE001
                logger.exception(
                    "Skipping image %s due to ground-truth error: %s",
                    image_path,
                    error,
                )
                continue

            image_data_url = image_to_data_url(
                image_path=image_path,
            )

            for model in MODELS:
                pretty_model = MODEL_DISPLAY_NAMES.get(model, model)
                for condition in CONDITIONS:
                    key = (image_path.name, model, condition)
                    if key in completed:
                        logger.info(
                            "Skipping already-completed: %s | %s | %s",
                            image_path.name,
                            pretty_model,
                            condition,
                        )
                        continue

                    job_idx += 1
                    job_prefix = (
                        f"[{job_idx}/{total_jobs}] {image_path.name} | "
                        f"{pretty_model} | {condition}"
                    )
                    logger.info("%s - running", job_prefix)

                    try:
                        row = _run_single_experiment(
                            condition=condition,
                            ground_truth=ground_truth,
                            image_data_url=image_data_url,
                            image_name=image_path.name,
                            model=model,
                        )
                        writer.writerow(row)
                        completed.add(key)
                        logger.info("%s - DONE (score=%s)", job_prefix, row["score"])
                    except Exception as error:  # noqa: BLE001
                        logger.exception("%s - FAILED", job_prefix)
                        writer.writerow(
                            {
                                "image": image_path.name,
                                "model": model,
                                "model_display": pretty_model,
                                "condition": condition,
                                "timestamp": int(time.time()),
                                "raw_answer_step1": None,
                                "raw_answer_step2": None,
                                "raw_answer": f"[ERROR] {error}",
                                "score": None,
                                "score_label": None,
                                "grading_raw": None,
                            },
                        )

                    time.sleep(sleep_seconds)

    logger.info("Directory experiment complete. CSV saved to %s", output_csv)
    return output_csv
