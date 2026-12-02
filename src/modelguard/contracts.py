"""Shared v0 input and compilation-plan contracts; no model calls or training.

Keep this contract compatible across browser, API, CLI and future workers.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re

SCHEMA_VERSION = "0.1"
METHODS = ("auto", "prompt", "lora", "weightspace")
MAX_INPUT_CHARS = 80_000


class InputError(ValueError):
    """Invalid user-facing specialization request."""


@dataclass(frozen=True)
class SkillInput:
    text: str
    kind: str = "skill"
    method: str = "auto"

    def __post_init__(self):
        if self.kind not in ("skill", "harness"):
            raise InputError("kind must be 'skill' or 'harness'")
        if self.method not in METHODS:
            raise InputError("method must be one of: " + ", ".join(METHODS))
        if not isinstance(self.text, str) or not self.text.strip():
            raise InputError("Provide a nonempty skill or harness description")
        if len(self.text) > MAX_INPUT_CHARS:
            raise InputError("Input is too large for the v0 preview (80,000 characters)")


def _first_heading(text: str) -> str | None:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return None


def _frontmatter_name(text: str) -> str | None:
    """Only inspect a simple name field; this is not a full YAML parser."""
    if not text.startswith("---\n"):
        return None
    parts = text.split("\n---\n", 1)
    if len(parts) != 2:
        return None
    for line in parts[0].splitlines():
        match = re.fullmatch(r"name:\s*['\"]?([^'\"]+)['\"]?\s*", line.strip())
        if match:
            return match.group(1).strip()
    return None


def inspect(value: SkillInput) -> dict:
    name = (_frontmatter_name(value.text) or _first_heading(value.text)
            or ("Untitled skill" if value.kind == "skill" else "Untitled harness"))
    digest = hashlib.sha256(value.text.encode("utf-8")).hexdigest()
    return {
        "schema_version": SCHEMA_VERSION,
        "source_kind": value.kind,
        "name": name[:120],
        "source_sha256": digest,
        "characters": len(value.text),
        "requested_method": value.method,
        "review_required": True,
        "status": "inspected_only",
        "limitations": [
            "No teacher has extracted or verified rules",
            "No training data, adapter, or deployed agent was produced",
        ],
    }


def plan(value: SkillInput) -> dict:
    result = inspect(value)
    result["status"] = "plan_only"
    result["steps"] = [
        {"id": "analyze", "owner": "compiler", "status": "not_started"},
        {"id": "generate", "owner": "compiler", "status": "not_started"},
        {"id": "verify", "owner": "compiler", "status": "not_started"},
        {"id": "baseline", "owner": "evaluation", "status": "not_started"},
        {"id": "adapt", "owner": "finetuning_or_weightspace", "status": "not_started"},
        {"id": "compare", "owner": "evaluation", "status": "not_started"},
        {"id": "package", "owner": "delivery", "status": "not_started"},
    ]
    result["approval_gates"] = ["review_skill", "approve_labels", "review_eval", "approve_delivery"]
    return result
