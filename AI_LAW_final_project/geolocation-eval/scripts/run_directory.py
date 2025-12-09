# scripts/run_directory.py

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from geoloc_eval.experiment import run_directory_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run geolocation evaluation on all images in a directory.",
    )
    parser.add_argument(
        "--images-dir",
        type=str,
        required=True,
        help="Directory containing images to evaluate.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Directory where the result CSV will be written.",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=1.0,
        help="Optional delay between model calls (to be gentle with Poe).",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    args = parse_args()
    images_dir = Path(args.images_dir)
    output_dir = Path(args.output_dir)

    run_directory_experiment(
        images_dir=images_dir,
        output_dir=output_dir,
        sleep_seconds=args.sleep_seconds,
    )


if __name__ == "__main__":
    main()
