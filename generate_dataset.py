#!/usr/bin/env python3
"""
Generate a synthetic social messaging dataset using real LLM calls.

The script reads `prompt.txt`, uses the OpenAI Responses API in multiple stages,
and writes a final JSON file matching the requested dataset schema.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - runtime dependency check
    OpenAI = None


DEFAULT_MODEL = "gpt-5"
DEFAULT_USER_COUNT = 20
DEFAULT_THREAD_COUNT = 36
DEFAULT_BATCH_SIZE = 6
RELATIONSHIP_TYPES = [
    "friend",
    "coworker",
    "classmate",
    "family",
    "neighbor",
    "online_community_member",
]

WORLD_PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "users": {
            "type": "array",
            "items": {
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
                    "voice_profile": {
                        "type": "object",
                        "properties": {
                            "education_level": {"type": "string"},
                            "occupation": {"type": "string"},
                            "employment_status": {"type": "string"},
                            "income_bracket": {"type": "string"},
                            "family_status": {"type": "string"},
                            "housing_type": {"type": "string"},
                            "interests": {"type": "array", "items": {"type": "string"}},
                            "personality_traits": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "political_engagement_level": {"type": "string"},
                            "technology_usage_level": {"type": "string"},
                            "online_behavior_style": {"type": "string"},
                            "daily_activity_pattern": {"type": "string"},
                            "message_style": {"type": "string"},
                            "activity_pattern": {"type": "string"},
                            "conversation_tendency": {"type": "string"},
                        },
                        "required": [
                            "education_level",
                            "occupation",
                            "employment_status",
                            "income_bracket",
                            "family_status",
                            "housing_type",
                            "interests",
                            "personality_traits",
                            "political_engagement_level",
                            "technology_usage_level",
                            "online_behavior_style",
                            "daily_activity_pattern",
                            "message_style",
                            "activity_pattern",
                            "conversation_tendency",
                        ],
                        "additionalProperties": False,
                    },
                },
                "required": ["user_id", "profile", "voice_profile"],
                "additionalProperties": False,
            },
        },
        "relationships": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "user_a": {"type": "string"},
                    "user_b": {"type": "string"},
                    "relationship_type": {"type": "string"},
                },
                "required": ["user_a", "user_b", "relationship_type"],
                "additionalProperties": False,
            },
        },
        "group_chats": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "group_id": {"type": "string"},
                    "name": {"type": "string"},
                    "theme": {"type": "string"},
                    "participants": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["group_id", "name", "theme", "participants"],
                "additionalProperties": False,
            },
        },
        "timeline_anchors": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "anchor_id": {"type": "string"},
                    "date": {"type": "string"},
                    "summary": {"type": "string"},
                    "referenced_by_user_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": ["anchor_id", "date", "summary", "referenced_by_user_ids"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["users", "relationships", "group_chats", "timeline_anchors"],
    "additionalProperties": False,
}

THREAD_SPEC_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "threads": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "conversation_id": {"type": "string"},
                    "participants": {"type": "array", "items": {"type": "string"}},
                    "thread_type": {"type": "string"},
                    "topic": {"type": "string"},
                    "continuity_notes": {"type": "string"},
                    "timeframe_start": {"type": "string"},
                    "timeframe_end": {"type": "string"},
                    "target_message_count": {"type": "integer"},
                },
                "required": [
                    "conversation_id",
                    "participants",
                    "thread_type",
                    "topic",
                    "continuity_notes",
                    "timeframe_start",
                    "timeframe_end",
                    "target_message_count",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["threads"],
    "additionalProperties": False,
}

THREAD_BATCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "threads": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "conversation_id": {"type": "string"},
                    "participants": {"type": "array", "items": {"type": "string"}},
                    "messages": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "timestamp": {"type": "string"},
                                "sender_id": {"type": "string"},
                                "message": {"type": "string"},
                            },
                            "required": ["timestamp", "sender_id", "message"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["conversation_id", "participants", "messages"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["threads"],
    "additionalProperties": False,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt-file", default="prompt.txt")
    parser.add_argument("--output", default="dataset.json")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--users", type=int, default=DEFAULT_USER_COUNT)
    parser.add_argument("--months", type=int, default=4)
    parser.add_argument("--threads", type=int, default=DEFAULT_THREAD_COUNT)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--retries", type=int, default=3)
    return parser.parse_args()


def load_prompt_definition(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8").strip()


def build_generation_brief(raw_prompt: str) -> str:
    return (
        f"{raw_prompt}\n\n"
        "Implementation note: the final profile exposed in the output JSON should stay sparse "
        "for now and only include name, age, gender, city, and state. You may still create "
        "richer internal persona metadata to drive realistic message generation."
    )


def call_structured_json(
    client: OpenAI,
    *,
    model: str,
    schema_name: str,
    schema: dict[str, Any],
    system_prompt: str,
    user_prompt: str,
    retries: int,
) -> dict[str, Any]:
    last_error: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            response = client.responses.create(
                model=model,
                input=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                text={
                    "format": {
                        "type": "json_schema",
                        "name": schema_name,
                        "schema": schema,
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

    raise RuntimeError(f"Structured generation failed after {retries} attempts: {last_error}")


def normalize_relationships(plan: dict[str, Any]) -> None:
    user_ids = {user["user_id"] for user in plan["users"]}
    seen: set[tuple[str, str]] = set()
    cleaned: list[dict[str, str]] = []

    for rel in plan["relationships"]:
        a = rel["user_a"]
        b = rel["user_b"]
        if a == b or a not in user_ids or b not in user_ids:
            continue
        key = tuple(sorted((a, b)))
        if key in seen:
            continue
        seen.add(key)
        rel_type = rel["relationship_type"]
        if rel_type not in RELATIONSHIP_TYPES:
            rel_type = "friend"
        cleaned.append({"user_a": key[0], "user_b": key[1], "relationship_type": rel_type})

    degree = defaultdict(int)
    for rel in cleaned:
        degree[rel["user_a"]] += 1
        degree[rel["user_b"]] += 1

    candidates = sorted(user_ids)
    for user_id in candidates:
        while degree[user_id] < 3:
            partner = next(
                (
                    other
                    for other in candidates
                    if other != user_id
                    and degree[other] < 8
                    and tuple(sorted((user_id, other))) not in seen
                ),
                None,
            )
            if partner is None:
                break
            key = tuple(sorted((user_id, partner)))
            seen.add(key)
            cleaned.append(
                {"user_a": key[0], "user_b": key[1], "relationship_type": "friend"}
            )
            degree[user_id] += 1
            degree[partner] += 1

    plan["relationships"] = cleaned


def generate_world_plan(
    client: OpenAI,
    *,
    model: str,
    generation_brief: str,
    user_count: int,
    start_date: datetime,
    end_date: datetime,
    retries: int,
) -> dict[str, Any]:
    system_prompt = (
        "You are building a high-realism synthetic social messaging world model. "
        "Return valid JSON only. Do not include explanations."
    )
    user_prompt = f"""
Create the internal world plan for a synthetic dataset with exactly {user_count} users in the United States.

You must follow this brief:
{generation_brief}

Additional requirements:
- User ids must be user_01 through user_{user_count:02d}.
- The final profile object must only include: name, age, gender, city, state.
- Still create rich internal voice_profile fields to shape realistic conversations.
- Cover these age bands across the dataset: 13-17, 18-24, 25-35, 35-55.
- Distribute users across West Coast, Midwest, Northeast, South, and Mountain states.
- Each user must have 3-8 distinct relationships.
- Include several group chats with realistic overlapping membership.
- Create 10-16 timeline anchors between {start_date:%Y-%m-%d} and {end_date:%Y-%m-%d}.
- Keep names unique.
"""
    plan = call_structured_json(
        client,
        model=model,
        schema_name="world_plan",
        schema=WORLD_PLAN_SCHEMA,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        retries=retries,
    )
    normalize_relationships(plan)
    return plan


def generate_thread_specs(
    client: OpenAI,
    *,
    model: str,
    generation_brief: str,
    world_plan: dict[str, Any],
    thread_count: int,
    start_date: datetime,
    end_date: datetime,
    retries: int,
) -> list[dict[str, Any]]:
    system_prompt = (
        "You are designing realistic recurring conversation threads for an existing social graph. "
        "Return valid JSON only."
    )
    user_prompt = f"""
Using the world plan below, design exactly {thread_count} conversation threads that can later be expanded into messages.

Brief:
{generation_brief}

Rules:
- Include a mix of direct messages and group chats.
- Most threads should be 2-person DMs, but include realistic group threads too.
- Use only users and groups from the world plan.
- Make threads reference ongoing relationships, earlier events, local context, and repeated topics.
- Spread threads across {start_date:%Y-%m-%d} through {end_date:%Y-%m-%d}.
- target_message_count should usually be between 18 and 42.
- Ensure every user appears in multiple threads.

World plan JSON:
{json.dumps(world_plan, indent=2)}
"""
    payload = call_structured_json(
        client,
        model=model,
        schema_name="thread_specs",
        schema=THREAD_SPEC_SCHEMA,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        retries=retries,
    )
    return payload["threads"]


def chunked(items: list[Any], size: int) -> list[list[Any]]:
    return [items[i:i + size] for i in range(0, len(items), size)]


def generate_thread_batch(
    client: OpenAI,
    *,
    model: str,
    generation_brief: str,
    world_plan: dict[str, Any],
    thread_specs: list[dict[str, Any]],
    retries: int,
) -> list[dict[str, Any]]:
    system_prompt = (
        "You write realistic text-message conversations for a synthetic dataset. "
        "Return valid JSON only, with naturalistic messages and no commentary."
    )
    user_prompt = f"""
Expand the thread specs below into actual messages.

Follow the brief:
{generation_brief}

Hard rules:
- Keep messages casual and human, not polished.
- Use lowercase often, include slang/abbreviations/typos occasionally, and emoji only sometimes.
- Messages must reflect the specific users' voice profiles, ages, interests, jobs, and activity patterns.
- Let conversations wander naturally.
- Include callbacks to earlier timeline anchors or prior shared experiences when appropriate.
- Timestamps must be in ascending order within each thread and use format YYYY-MM-DDTHH:MM:SS.
- Every sender_id must be one of that thread's participants.
- Respect target_message_count closely.

World plan JSON:
{json.dumps(world_plan, indent=2)}

Thread specs JSON:
{json.dumps(thread_specs, indent=2)}
"""
    payload = call_structured_json(
        client,
        model=model,
        schema_name="thread_batch",
        schema=THREAD_BATCH_SCHEMA,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        retries=retries,
    )
    return payload["threads"]


def validate_threads(threads: list[dict[str, Any]]) -> None:
    for thread in threads:
        participants = set(thread["participants"])
        timestamps = [msg["timestamp"] for msg in thread["messages"]]
        if timestamps != sorted(timestamps):
            raise ValueError(f"Thread {thread['conversation_id']} has unsorted timestamps")
        for msg in thread["messages"]:
            if msg["sender_id"] not in participants:
                raise ValueError(
                    f"Thread {thread['conversation_id']} has sender outside participants"
                )


def assemble_dataset(
    world_plan: dict[str, Any],
    threads: list[dict[str, Any]],
) -> dict[str, Any]:
    users_by_id = {
        user["user_id"]: {
            "user_id": user["user_id"],
            "profile": user["profile"],
            "conversation_history": [],
        }
        for user in world_plan["users"]
    }

    for thread in threads:
        thread_copy = {
            "conversation_id": thread["conversation_id"],
            "participants": thread["participants"],
            "messages": thread["messages"],
        }
        for user_id in thread["participants"]:
            if user_id in users_by_id:
                users_by_id[user_id]["conversation_history"].append(thread_copy)

    for user in users_by_id.values():
        user["conversation_history"].sort(
            key=lambda convo: convo["messages"][0]["timestamp"] if convo["messages"] else ""
        )

    ordered_users = [
        users_by_id[user["user_id"]]
        for user in sorted(world_plan["users"], key=lambda item: item["user_id"])
    ]
    return {"users": ordered_users}


def ensure_runtime_prereqs() -> None:
    if OpenAI is None:
        raise RuntimeError(
            "The OpenAI SDK is not installed. Run `pip install -r requirements.txt` first."
        )
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set in the environment.")


def main() -> None:
    args = parse_args()
    ensure_runtime_prereqs()

    prompt_path = Path(args.prompt_file)
    output_path = Path(args.output)
    generation_brief = build_generation_brief(load_prompt_definition(prompt_path))

    end_date = datetime.now().replace(microsecond=0)
    start_date = end_date - timedelta(days=args.months * 30)

    client = OpenAI()

    print(f"Generating world plan with model {args.model}...")
    world_plan = generate_world_plan(
        client,
        model=args.model,
        generation_brief=generation_brief,
        user_count=args.users,
        start_date=start_date,
        end_date=end_date,
        retries=args.retries,
    )

    print("Generating conversation thread specs...")
    thread_specs = generate_thread_specs(
        client,
        model=args.model,
        generation_brief=generation_brief,
        world_plan=world_plan,
        thread_count=args.threads,
        start_date=start_date,
        end_date=end_date,
        retries=args.retries,
    )

    print("Generating message batches...")
    all_threads: list[dict[str, Any]] = []
    batches = chunked(thread_specs, args.batch_size)
    for index, batch in enumerate(batches, start=1):
        print(f"  batch {index}/{len(batches)}")
        generated = generate_thread_batch(
            client,
            model=args.model,
            generation_brief=generation_brief,
            world_plan=world_plan,
            thread_specs=batch,
            retries=args.retries,
        )
        all_threads.extend(generated)

    validate_threads(all_threads)
    dataset = assemble_dataset(world_plan, all_threads)
    output_path.write_text(json.dumps(dataset, indent=2, ensure_ascii=False), encoding="utf-8")

    total_messages = sum(
        len(conversation["messages"])
        for user in dataset["users"]
        for conversation in user["conversation_history"]
    )
    print(f"Wrote {output_path}")
    print(f"Users: {len(dataset['users'])}")
    print(f"Shared threads: {len(all_threads)}")
    print(f"Per-user stored messages: {total_messages}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover - CLI surface
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
