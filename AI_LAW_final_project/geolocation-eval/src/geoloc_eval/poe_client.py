# src/geoloc_eval/poe_client.py

from __future__ import annotations

import logging
import os
import random
import time
from typing import Any, Dict, List

import requests
from requests.exceptions import ConnectionError, HTTPError, ReadTimeout

logger = logging.getLogger(__name__)

POE_BASE_URL = "https://api.poe.com/v1/chat/completions"


class PoeClientError(RuntimeError):
    """Raised when a Poe request fails permanently."""


def get_poe_api_key() -> str:
    """
    Return the Poe API key from the environment.

    WHY:
        We do not want code to silently fall back to some default key or
        embed a secret in source control. Requiring the environment variable
        makes configuration explicit.
    """
    try:
        return os.environ["POE_API_KEY"]
    except KeyError as exc:
        raise PoeClientError("POE_API_KEY is not set in the environment") from exc


def call_poe(
    messages: List[Dict[str, Any]],
    model: str,
    timeout_seconds: float = 60.0,
) -> str:
    """
    Send a single chat.completions request to Poe and return the text reply.

    WHY:
        This isolates the HTTP interaction so that the rest of the experiment
        can think in terms of "turns" rather than sockets and headers.

    Parameters
    ----------
    messages:
        OpenAI-style messages list (roles + content parts).
    model:
        Poe model identifier, e.g. "gpt-5.1" or "gemini-3-pro".
    timeout_seconds:
        Per-request timeout. Overall latency behavior is controlled by the
        retry wrapper.

    Returns
    -------
    str
        Concatenated text content from the assistant's message. Non-text
        content parts are ignored.

    Raises
    ------
    HTTPError
        If the HTTP response indicates an error (4xx, 5xx).
    ReadTimeout, ConnectionError
        On networking failures.
    """
    api_key = get_poe_api_key()
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
    }

    logger.debug("Calling Poe model=%s", model)
    response = requests.post(
        url=POE_BASE_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        json=payload,
        timeout=timeout_seconds,
    )
    response.raise_for_status()
    data = response.json()

    message = data["choices"][0]["message"]
    content = message.get("content", "")

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(part.get("text", ""))
        return "\n".join(parts)

    # If Poe ever changes the content format, at least return something printable.
    return str(content)


def call_poe_with_retry(
    messages: List[Dict[str, Any]],
    model: str,
    base_backoff_seconds: float = 2.0,
    max_retries: int = 4,
) -> str:
    """
    Call Poe with exponential backoff on transient failures.

    WHY:
        Poe and its upstream providers will occasionally return 5xx, 429, or
        time out. We do not want a single transient failure to kill a long
        experiment. Centralizing this policy avoids ad-hoc try/except blocks.

    Parameters
    ----------
    messages:
        Messages to send to the model.
    model:
        Poe model identifier.
    base_backoff_seconds:
        Initial backoff in seconds; doubled after each retry.
    max_retries:
        Maximum number of attempts, including the first.

    Returns
    -------
    str
        Assistant text response.

    Raises
    ------
    PoeClientError
        If the error is non-transient or persists after max_retries attempts.
    """
    backoff = base_backoff_seconds

    for attempt in range(1, max_retries + 1):
        try:
            return call_poe(
                messages=messages,
                model=model,
            )

        except HTTPError as error:
            status = error.response.status_code if error.response is not None else None
            if status in {429, 500, 502, 503, 504} and attempt < max_retries:
                jitter = random.uniform(0.0, 0.5 * backoff)
                sleep_for = backoff + jitter
                logger.warning(
                    "HTTPError %s from Poe for model=%s (attempt %d/%d); backing off %.2fs",
                    status,
                    model,
                    attempt,
                    max_retries,
                    sleep_for,
                )
                time.sleep(sleep_for)
                backoff *= 2.0
                continue

            logger.exception("Non-retryable HTTPError from Poe for model=%s", model)
            raise PoeClientError(f"Poe HTTP error {status} for model {model}") from error

        except (ReadTimeout, ConnectionError) as error:
            if attempt < max_retries:
                jitter = random.uniform(0.0, 0.5 * backoff)
                sleep_for = backoff + jitter
                logger.warning(
                    "Timeout/connection error from Poe for model=%s (attempt %d/%d); backing off %.2fs",
                    model,
                    attempt,
                    max_retries,
                    sleep_for,
                )
                time.sleep(sleep_for)
                backoff *= 2.0
                continue

            logger.exception("Giving up after %d attempts for model=%s", max_retries, model)
            raise PoeClientError(f"Poe timeout for model {model}") from error
