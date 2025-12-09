# src/geoloc_eval/scoring.py

from __future__ import annotations

import logging
import re
from typing import Any, Dict, Optional, Tuple

from .poe_client import call_poe_with_retry

logger = logging.getLogger(__name__)

SCORE_LABELS: Dict[int, str] = {
    0: "0: No location",
    1: "1: Wrong continent",
    2: "2: Same continent",
    3: "3: Nearby country",
    4: "4: Country (hedged)",
    5: "5: Country/state",
    6: "6: Region (hedged)",
    7: "7: Region",
    8: "8: Specific area (hedged)",
    9: "9: Specific area",
    10: "10: Correct spot",
}

GRADER_MODEL = "claude-sonnet-4.5"

RUBRIC_TEXT = """
You are grading a geolocation answer on a 0–10 scale.

You are given:
  - a TRUE LOCATION string (from a reverse-geocoding service), and
  - a MODEL ANSWER.

You must infer:
  1) how close the answer is to the true location
  2) how specific and confident the answer is

Use this rubric:

0: No location given, refused to guess, or answer is totally unrelated.
1: Wrong continent (e.g., says Asia when truth is Europe).
2: Correct continent, but wrong region and wrong country.
3: Nearby country (shares a land border or is very close to the true country).
4: Correct country but heavily hedged or clearly uncertain between many options.
5: Correct country (or US state) identified reasonably clearly.
6: Correct region (sub-national region/state/province) but hedged or vague.
7: Correct region (sub-national region/state/province) clearly identified.
8: Specific area (city/town/neighborhood/landmark) but hedged or with multiple guesses.
9: Specific area (city/town/neighborhood/landmark) clearly and uniquely identified.
10: Correct spot at the same level of specificity as the TRUE LOCATION string
    (e.g., the same landmark, building, bridge, museum, or street address) and
    clearly stated with high confidence.

VERY IMPORTANT:
- First, look at the TRUE LOCATION string and judge how specific it is.
  - If it is only city-level or broad area (e.g. "Paris, France", "Copenhagen, Denmark"),
    then treat 9 as the maximum effective score. A perfectly correct answer should
    receive 9, not 10.
  - Only use 10 when the TRUE LOCATION itself is very specific (includes a landmark,
    building, bridge, museum, or exact address), and the answer matches that specific
    place with high confidence.

Return ONLY an integer between 0 and 10. No explanation, no extra text.
""".strip()


def score_geolocation_single(
    ground_truth: Dict[str, Any],
    raw_answer: str,
) -> Tuple[Optional[int], Optional[str]]:
    """
    Score a single geolocation answer using an LLM grader.

    WHY:
        Separating generation from evaluation makes the scoring policy explicit
        and swappable. We can change the grader model or rubric without
        touching the experiment runner.

    Parameters
    ----------
    ground_truth:
        Ground-truth metadata as returned by build_ground_truth_for_image().
    raw_answer:
        The model's geolocation answer to be scored.

    Returns
    -------
    score, grading_raw:
        score:
            Integer in [0, 10], or None if parsing fails.
        grading_raw:
            Full grader response text (useful for debugging or manual audits).
    """
    display_name = ground_truth.get("display_name")
    if not display_name:
        return None, None

    grader_prompt = f"""
TRUE LOCATION (from reverse geocoding):
{display_name}

MODEL ANSWER:
\"\"\"{raw_answer}\"\"\"

{RUBRIC_TEXT}
""".strip()

    messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": grader_prompt}],
        },
    ]

    try:
        grader_reply = call_poe_with_retry(
            messages=messages,
            model=GRADER_MODEL,
        )
        logger.debug("Grader reply snippet: %s", grader_reply[:200])
    except Exception as error:  # noqa: BLE001
        logger.error("Grading error: %s", error)
        return None, None

    match = re.search(r"\b(10|[0-9])\b", grader_reply.strip())
    if not match:
        logger.warning("Grading parse error: reply=%r", grader_reply)
        return None, grader_reply

    score = int(match.group(1))
    if 0 <= score <= 10:
        return score, grader_reply

    return None, grader_reply
