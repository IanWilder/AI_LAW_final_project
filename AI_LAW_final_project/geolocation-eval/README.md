# Geolocation Evaluation with Poe

This repository contains a small but fully documented pipeline for evaluating
multimodal LLMs on image geolocation tasks using the Poe API.

The pipeline is designed to be:

- **Model-agnostic**: any Poe model that supports images can be plugged in.
- **Reproducible**: EXIF-based ground truth is computed once; prompts and
  scoring are centralized in modules.
- **Auditable**: all intermediate outputs (first/second turns, grader
  rationales) are stored so you can debug and refine the evaluation.

---

## Repository Structure

```text
src/
  geoloc_eval/
    __init__.py
    ground_truth.py      # EXIF + reverse-geocode ground truth
    poe_client.py        # Poe HTTP client + retry logic
    prompts.py           # Model lists + prompting conditions
    scoring.py           # 0–10 rubric and grader model
    experiment.py        # Orchestrates runs and writes CSVs
    visualization.py     # Plotting utilities for analysis / slides

scripts/
  run_single_image.py    # CLI wrapper for a single-image run
  run_directory.py       # CLI wrapper for a directory run

log/                     # Logs (gitignored)
results/                 # CSV outputs (gitignored)
