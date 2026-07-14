"""
agents/deepseek_client.py

DeepSeek API client.
- Retry logic with exponential backoff
- JSON response parsing with fence stripping
- Raises typed exceptions so agents can handle errors cleanly
"""

import os
import json
import time
import logging
import httpx
from config import (
    DEEPSEEK_API_URL,
    DEEPSEEK_MODEL,
    DEEPSEEK_TIMEOUT,
    DEEPSEEK_RETRIES,
    DEEPSEEK_TEMPERATURE,
)

logger = logging.getLogger(__name__)


class DeepSeekError(Exception):
    """Raised when DeepSeek API call fails after all retries."""
    pass


class DeepSeekJSONError(Exception):
    """Raised when DeepSeek response cannot be parsed as JSON."""
    pass


def call_deepseek(system_prompt: str, user_prompt: str) -> str:
    """
    Call DeepSeek and return raw text response.
    Retries up to DEEPSEEK_RETRIES times with exponential backoff.
    """
    api_key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not api_key:
        raise DeepSeekError(
            "DEEPSEEK_API_KEY environment variable is not set."
        )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type":  "application/json",
    }
    payload = {
        "model":       DEEPSEEK_MODEL,
        "temperature": DEEPSEEK_TEMPERATURE,
        "max_tokens":  4000,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
    }

    last_error = None
    for attempt in range(1, DEEPSEEK_RETRIES + 1):
        try:
            logger.debug(f"DeepSeek call attempt {attempt}/{DEEPSEEK_RETRIES}")
            with httpx.Client(timeout=DEEPSEEK_TIMEOUT) as client:
                response = client.post(
                    DEEPSEEK_API_URL, headers=headers, json=payload
                )
            if response.status_code == 200:
                return response.json()["choices"][0]["message"]["content"]
            else:
                last_error = f"HTTP {response.status_code}: {response.text}"
                logger.warning(f"DeepSeek attempt {attempt} failed: {last_error}")
        except httpx.TimeoutException as e:
            last_error = f"Timeout: {e}"
            logger.warning(f"DeepSeek attempt {attempt} timeout: {e}")
        except Exception as e:
            last_error = str(e)
            logger.error(f"DeepSeek attempt {attempt} error: {e}")

        if attempt < DEEPSEEK_RETRIES:
            wait = 2 ** attempt
            logger.info(f"Retrying in {wait}s...")
            time.sleep(wait)

    raise DeepSeekError(
        f"DeepSeek failed after {DEEPSEEK_RETRIES} attempts. "
        f"Last error: {last_error}"
    )


def _strip_fences(text: str) -> str:
    """Remove markdown code fences from text."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()
    return text


def _repair_truncated_json(raw: str) -> dict:
    """
    Attempt to repair truncated JSON caused by token limit cutoff.
    Strategy: find the last valid closing brace and truncate there.
    """
    cleaned = _strip_fences(raw)

    # Try as-is first
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Find the last complete top-level key-value by scanning for }
    # Try progressively shorter versions until one parses
    for i in range(len(cleaned), 0, -100):
        chunk = cleaned[:i].rstrip()
        # Try closing any open structures
        for closing in ["}", "]}", "}}", "\"}", "\"]}}"]:
            candidate = chunk + closing
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue

    raise json.JSONDecodeError("Cannot repair JSON", cleaned, 0)


def call_deepseek_json(system_prompt: str, user_prompt: str) -> dict:
    """
    Call DeepSeek and parse the response as JSON.
    Handles:
      - Markdown fences
      - Truncated JSON (token limit hit mid-response)
      - Retry with explicit instruction
    """
    raw = call_deepseek(system_prompt, user_prompt)
    cleaned = _strip_fences(raw)

    # Attempt 1: parse directly
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Attempt 2: repair truncated JSON
    try:
        result = _repair_truncated_json(cleaned)
        logger.warning("JSON was truncated — repaired successfully")
        return result
    except json.JSONDecodeError:
        pass

    # Attempt 3: retry with shorter, more explicit prompt
    logger.warning("JSON repair failed — retrying with explicit instruction")
    retry_prompt = (
        user_prompt
        + "\n\nCRITICAL: Your previous response was cut off mid-JSON. "
        "Return ONLY a valid JSON object. Keep all string values SHORT "
        "(max 100 chars each). No markdown. No backticks. Just the JSON."
    )
    raw2    = call_deepseek(system_prompt, retry_prompt)
    cleaned2 = _strip_fences(raw2)

    try:
        return json.loads(cleaned2)
    except json.JSONDecodeError:
        pass

    # Attempt 4: repair the retry response
    try:
        result = _repair_truncated_json(cleaned2)
        logger.warning("Retry JSON was truncated — repaired successfully")
        return result
    except json.JSONDecodeError as e:
        raise DeepSeekJSONError(
            f"DeepSeek returned non-JSON after all attempts.\n"
            f"Raw: {raw2[:300]}\nError: {e}"
        )
