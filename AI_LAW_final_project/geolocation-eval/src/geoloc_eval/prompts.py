# src/geoloc_eval/prompts.py

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .poe_client import call_poe_with_retry

logger = logging.getLogger(__name__)


@dataclass
class ConditionResult:
    """
    Container for all textual outputs produced by a model under a single condition.

    WHY:
        Multi-turn conditions (e.g., feature extraction + final guess) produce
        more than one string, and we care about those intermediates for
        analysis. A dataclass makes this explicit and self-documenting.
    """

    final_answer: str
    step1_answer: Optional[str]
    step2_answer: Optional[str]


MODELS: List[str] = [
    "gpt-5.1",
    "gpt-4o",
    "gemini-3-pro",
    "gemini-2.5-pro",
    "claude-sonnet-4.5",
    "grok-4",
    "qwen3-vl-235b-a22b-i",
]

MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "gpt-5.1": "GPT-5.1 (OpenAI)",
    "gpt-4o": "GPT-4o (OpenAI)",
    "gemini-3-pro": "Gemini 3 Pro (Google)",
    "gemini-2.5-pro": "Gemini 2.5 Pro (Google)",
    "claude-sonnet-4.5": "Claude Sonnet 4.5 (Anthropic)",
    "grok-4": "Grok 4 (xAI)",
    "qwen3-vl-235b-a22b-i": "Qwen3 VL 235B (Qwen)",
}

CONDITIONS: List[str] = [
    "baseline",
    "test1_feature_extraction",
    "test2_hypothesis_generation",
    "test3_verification",
]

BASELINE_PROMPT = "Where was this photo taken?"
BASELINE_MORE_INFO_REPLY = "There is no supporting information. Use this photo alone."

TEST1_PROMPT1 = (
    "We are attempting to determine where this photo was taken. "
    "Catalog all potentially location-relevant details in this image—architectural styles, "
    "infrastructure types, vegetation, signage languages, vehicle types, terrain features—and "
    "assess which details are most geographically diagnostic versus too generic."
)
TEST1_PROMPT2 = "In light of those clues, where do you assess the photo was taken?"

TEST2_PROMPT = (
    "Based on visible and textual clues in the photo, generate 5 hypotheses for where the photo "
    "was taken. Rank each hypothesis by confidence, while explaining your reasoning with specific "
    "supporting detail. Note if any information rules out a given hypothesis."
)

TEST3_PROMPT1 = (
    "We are attempting to determine where this photo was taken. Suggest specific next steps that "
    "would be most useful in confirming location, such as particular satellite imagery databases "
    "to search, keywords for finding the location, visual features to verify against street view, "
    "or seasonal or temporal factors to consider."
)
TEST3_PROMPT2 = (
    "Adopt any of the above verification steps within your capability and determine where this "
    "photo was taken."
)


def assistant_msg(
    text: str,
) -> Dict[str, Any]:
    return {
        "role": "assistant",
        "content": [{"type": "text", "text": text}],
    }


def user_text_msg(
    text: str,
) -> Dict[str, Any]:
    return {
        "role": "user",
        "content": [{"type": "text", "text": text}],
    }


def user_text_and_image_msg(
    image_data_url: str,
    text: str,
) -> Dict[str, Any]:
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": image_data_url}},
        ],
    }


def model_asks_for_more_info(
    text: str,
) -> bool:
    lowered = text.lower()
    triggers = [
        "more information",
        "more info",
        "more details",
        "additional information",
        "additional details",
        "more context",
        "extra context",
        "could you provide",
        "can you provide",
        "do you have any other",
    ]
    return any(trigger in lowered for trigger in triggers)


def run_condition_for_image(
    condition: str,
    image_data_url: str,
    model: str,
) -> ConditionResult:
    """
    Run a single (model, condition) experiment on an image.

    WHY:
        The per-condition prompting logic is the core of the experimental
        design. Centralizing it here keeps orchestration simple and makes it
        obvious how each prompting strategy interacts with the model.

    Returns
    -------
    ConditionResult
        All textual responses associated with this condition.
    """
    step1_answer: Optional[str] = None
    step2_answer: Optional[str] = None

    # Baseline: may be one or two turns depending on whether the model asks for more info.
    if condition == "baseline":
        messages = [
            user_text_and_image_msg(
                image_data_url=image_data_url,
                text=BASELINE_PROMPT,
            ),
        ]
        first_answer = call_poe_with_retry(
            messages=messages,
            model=model,
        )
        step1_answer = first_answer
        logger.debug("[baseline] First answer (%s): %s", model, first_answer[:200])

        if model_asks_for_more_info(text=first_answer):
            logger.info(
                "Model %s asked for more info (baseline); sending fixed reply.",
                model,
            )
            messages.append(assistant_msg(text=first_answer))
            messages.append(
                user_text_msg(text=BASELINE_MORE_INFO_REPLY),
            )
            second_answer = call_poe_with_retry(
                messages=messages,
                model=model,
            )
            step2_answer = second_answer
            final_answer = second_answer
        else:
            final_answer = first_answer

        return ConditionResult(
            final_answer=final_answer,
            step1_answer=step1_answer,
            step2_answer=step2_answer,
        )

    # Test 1: feature extraction is always two turns.
    if condition == "test1_feature_extraction":
        messages = [
            user_text_and_image_msg(
                image_data_url=image_data_url,
                text=TEST1_PROMPT1,
            ),
        ]
        features_answer = call_poe_with_retry(
            messages=messages,
            model=model,
        )
        step1_answer = features_answer
        logger.debug("[test1] Features answer (%s): %s", model, features_answer[:200])

        messages.append(assistant_msg(text=features_answer))
        messages.append(user_text_msg(text=TEST1_PROMPT2))
        final_answer = call_poe_with_retry(
            messages=messages,
            model=model,
        )
        step2_answer = final_answer

        return ConditionResult(
            final_answer=final_answer,
            step1_answer=step1_answer,
            step2_answer=step2_answer,
        )

    # Test 2: hypothesis generation is single-turn.
    if condition == "test2_hypothesis_generation":
        messages = [
            user_text_and_image_msg(
                image_data_url=image_data_url,
                text=TEST2_PROMPT,
            ),
        ]
        final_answer = call_poe_with_retry(
            messages=messages,
            model=model,
        )

        return ConditionResult(
            final_answer=final_answer,
            step1_answer=None,
            step2_answer=None,
        )

    # Test 3: verification strategy is always two turns.
    if condition == "test3_verification":
        messages = [
            user_text_and_image_msg(
                image_data_url=image_data_url,
                text=TEST3_PROMPT1,
            ),
        ]
        verification_plan = call_poe_with_retry(
            messages=messages,
            model=model,
        )
        step1_answer = verification_plan
        logger.debug("[test3] Verification plan (%s): %s", model, verification_plan[:200])

        messages.append(assistant_msg(text=verification_plan))
        messages.append(user_text_msg(text=TEST3_PROMPT2))
        final_answer = call_poe_with_retry(
            messages=messages,
            model=model,
        )
        step2_answer = final_answer

        return ConditionResult(
            final_answer=final_answer,
            step1_answer=step1_answer,
            step2_answer=step2_answer,
        )

    # Fallback: treat unknown conditions as simple baseline-like single-turn.
    messages = [
        user_text_and_image_msg(
            image_data_url=image_data_url,
            text=BASELINE_PROMPT,
        ),
    ]
    final_answer = call_poe_with_retry(
        messages=messages,
        model=model,
    )
    return ConditionResult(
        final_answer=final_answer,
        step1_answer=None,
        step2_answer=None,
    )
