#!/usr/bin/env python3
"""
Generate per-user fingerprint summaries from `dataset_users_array.json`.

The script reads an array of user objects with nested conversation history,
extracts a compact behavioral context for each user, calls the OpenAI
Responses API to generate a structured summary, and writes the results to
another JSON file.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - runtime dependency check
    OpenAI = None


DEFAULT_MODEL = "gpt-5"
DEFAULT_INPUT = "dataset_users_array.json"
DEFAULT_OUTPUT = "user_fingerprints.json"
DEFAULT_MESSAGE_SAMPLE_LIMIT = 80

SUMMARY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "user_id": {"type": "string"},
        "profile": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"},
                "gender": {"type": "string"},
                "city": {"type": "string"},
                "state": {"type": "string"},
            },
            "required": ["name", "age", "gender", "city", "state"],
            "additionalProperties": False,
        },
        "fingerprint": {"type": "string"},
        "communication_style": {
            "type": "array",
            "items": {"type": "string"},
        },
        "recurring_topics": {
            "type": "array",
            "items": {"type": "string"},
        },
        "inferred_traits": {
            "type": "array",
            "items": {"type": "string"},
        },
        "relationship_signals": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": [
        "user_id",
        "profile",
        "fingerprint",
        "communication_style",
        "recurring_topics",
        "inferred_traits",
        "relationship_signals",
    ],
    "additionalProperties": False,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--message-sample-limit", type=int, default=DEFAULT_MESSAGE_SAMPLE_LIMIT)
    parser.add_argument("--retries", type=int, default=3)
    return parser.parse_args()


def ensure_runtime_prereqs() -> None:
    if OpenAI is None:
        raise RuntimeError(
            "The OpenAI SDK is not installed. Run `pip install -r requirements.txt` first."
        )
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set in the environment.")


def load_users(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Expected the input JSON to be a top-level array of user objects.")
    return payload


def collect_user_messages(
    user: dict[str, Any],
) -> tuple[list[dict[str, Any]], Counter[str], set[str]]:
    sent_messages: list[dict[str, Any]] = []
    topics = Counter()
    counterpart_ids: set[str] = set()

    for conversation in user.get("conversation_history", []):
        for participant in conversation.get("participants", []):
            if participant != user["user_id"]:
                counterpart_ids.add(participant)

        for message in conversation.get("messages", []):
            if message.get("sender_id") == user["user_id"]:
                sent_messages.append(
                    {
                        "timestamp": message.get("timestamp", ""),
                        "message": message.get("message", ""),
                        "conversation_id": conversation.get("conversation_id", ""),
                    }
                )

    for item in sent_messages:
        text = item["message"].lower()
        for keyword in (
            "work",
            "school",
            "game",
            "music",
            "movie",
            "family",
            "food",
            "weather",
            "health",
            "money",
            "travel",
            "dating",
            "project",
            "coffee",
        ):
            if keyword in text:
                topics[keyword] += 1

    sent_messages.sort(key=lambda item: item["timestamp"])
    return sent_messages, topics, counterpart_ids


def sample_messages(messages: list[dict[str, Any]], limit: int) -> list[dict[str, str]]:
    if len(messages) <= limit:
        return [{"timestamp": msg["timestamp"], "message": msg["message"]} for msg in messages]

    head_count = max(1, limit // 3)
    tail_count = max(1, limit // 3)
    middle_count = limit - head_count - tail_count
    middle_start = max(0, (len(messages) // 2) - (middle_count // 2))
    middle_slice = messages[middle_start:middle_start + middle_count]
    sampled = messages[:head_count] + middle_slice + messages[-tail_count:]
    return [{"timestamp": msg["timestamp"], "message": msg["message"]} for msg in sampled]


def build_user_context(user: dict[str, Any], message_sample_limit: int) -> dict[str, Any]:
    sent_messages, topics, counterpart_ids = collect_user_messages(user)
    message_lengths = [len(item["message"]) for item in sent_messages if item["message"]]
    avg_length = round(statistics.mean(message_lengths), 1) if message_lengths else 0
    sampled_messages = sample_messages(sent_messages, message_sample_limit)

    return {
        "user_id": user["user_id"],
        "profile": user["profile"],
        "conversation_count": len(user.get("conversation_history", [])),
        "counterpart_count": len(counterpart_ids),
        "sent_message_count": len(sent_messages),
        "average_message_length_chars": avg_length,
        "top_keyword_topics": [topic for topic, _ in topics.most_common(8)],
        "message_samples": sampled_messages,
    }


def call_structured_json(
    client: OpenAI,
    *,
    model: str,
    user_context: dict[str, Any],
    retries: int,
) -> dict[str, Any]:
    last_error: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            response = client.responses.create(
                model=model,
                input=[
                    {
                        "role": "system",
                        "content": (
                            "You create concise user fingerprints from demographic data and "
                            "conversation history. Return valid JSON only."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            "Create a compact but information-dense fingerprint summary for this user.\n"
                            "Ground every inference in the provided profile and message samples.\n"
                            "Do not invent facts that are not reasonably supported.\n"
                            "The fingerprint should read like a one-paragraph characterization of the "
                            "person's vibe, habits, and likely role in conversations.\n\n"
                            f"User context JSON:\n{json.dumps(user_context, ensure_ascii=False, indent=2)}"
                        ),
                    },
                ],
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "user_fingerprint",
                        "schema": SUMMARY_SCHEMA,
                        "strict": True,
                    }
                },
            )
            if getattr(response, "status", None) == "incomplete":
                reason = getattr(getattr(response, "incomplete_details", None), "reason", "unknown")
                raise RuntimeError(f"Model output was incomplete: {reason}")
            if not getattr(response, "output_text", None):
                raise RuntimeError("Model returned empty output_text")
            return json.loads(response.output_text)
        except Exception as exc:  # pragma: no cover - network/runtime path
            last_error = exc
            if attempt == retries:
                break
            time.sleep(attempt * 2)

    raise RuntimeError(f"Structured summarization failed after {retries} attempts: {last_error}")


def summarize_users(
    client: OpenAI,
    users: list[dict[str, Any]],
    *,
    model: str,
    message_sample_limit: int,
    retries: int,
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []

    for index, user in enumerate(users, start=1):
        print(f"Summarizing {user['user_id']} ({index}/{len(users)})...")
        context = build_user_context(user, message_sample_limit)
        summary = call_structured_json(
            client,
            model=model,
            user_context=context,
            retries=retries,
        )
        summaries.append(summary)

    return summaries


def main() -> None:
    args = parse_args()
    ensure_runtime_prereqs()

    input_path = Path(args.input)
    output_path = Path(args.output)
    users = load_users(input_path)
    client = OpenAI()

    summaries = summarize_users(
        client,
        users,
        model=args.model,
        message_sample_limit=args.message_sample_limit,
        retries=args.retries,
    )

    output_path.write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover - CLI surface
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
