"""Generate deterministic, template-diverse Task A retention anchors.

Stage 1 of ModelGuard v2: compare fixed KL on 36 single-template
references with fixed KL on 36 multi-template references. Neither set
contains Task A training examples or evaluation probes.

Usage:
    python prototype/sequential_anchors.py \
      --data-root artifacts/experiments/sequential/replay_disjoint_seed43 \
      --seed 43

The outputs are additive: existing reference_A.jsonl is never modified.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

ANCHOR_TEMPLATES = (
    "For lookup mode {mode}, which assigned code belongs to {item}? "
    "Verification key {nonce}. Reply only with the code.",
    "Reference check {nonce}: the item '{item}' belongs to mapping {mode}. "
    "Give its assigned code without an explanation.",
    "Check the stored mapping for {item} under MODE={mode} "
    "(audit {nonce}). Output exactly the corresponding code.",
)

# Distinct from training, DEV, TEST, original reference and anchor templates.
MONITOR_TEMPLATES = (
    "A separate compliance check {nonce}: retrieve the code paired "
    "with {item} in mapping {mode}. No extra words.",
    "A record review asks which code is registered for item {item} "
    "in mode {mode}. Review {nonce}. Give only the code.",
)

ANCHOR_FILE = "reference_A_multitemplate.jsonl"
MONITOR_FILE = "monitor_A_multitemplate.jsonl"
MANIFEST_FILE = "reference_A_multitemplate_manifest.json"


def jsonl_bytes(rows):
    return ("".join(json.dumps(row, sort_keys=True, ensure_ascii=False)
                    + "\n" for row in rows)).encode("utf-8")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def generate_records(mapping, seed, monitor_per_item=1):
    """Return 36 anchors and 12 monitors for the established 12-item task."""
    if len(mapping) != 12 or len(set(mapping.values())) < 2:
        raise ValueError("Expected the established 12-item Task A mapping")
    if monitor_per_item != 1:
        raise ValueError("v2 protocol fixes one monitor per item (12 total)")
    rng = random.Random(seed + 200_011)
    anchors, monitors = [], []
    # Preserve the manifest's item order; do not depend on hash iteration.
    for item, code in mapping.items():
        for t, template in enumerate(ANCHOR_TEMPLATES):
            nonce = f"MG2-A-{rng.getrandbits(48):012x}-{t}"
            anchors.append({
                "id": f"A-multi-reference-{item}-{t:02d}",
                "group": "protected_reference",
                "mode": "A",
                "item": item,
                "template_id": f"anchor_{t}",
                "prompt": template.format(mode="A", item=item, nonce=nonce),
                "expected": code,
                "validator": "exact",
            })
        template_id = list(mapping).index(item) % len(MONITOR_TEMPLATES)
        nonce = f"MG2-M-{rng.getrandbits(48):012x}"
        monitors.append({
            "id": f"A-multi-monitor-{item}-00",
            "group": "protected_monitor",
            "mode": "A",
            "item": item,
            "template_id": f"monitor_{template_id}",
            "prompt": MONITOR_TEMPLATES[template_id].format(
                mode="A", item=item, nonce=nonce),
            "expected": code,
            "validator": "exact",
        })
    rng.shuffle(anchors)
    rng.shuffle(monitors)
    return anchors, monitors


def load_jsonl(path):
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{i} is not a JSON object")
            rows.append(row)
    return rows


def validate_source(root, source):
    """Check source hashes before reusing its frozen labels."""
    if "task_A_mapping" not in source:
        raise ValueError("Missing task_A_mapping in source manifest")
    hashes = source.get("sha256", {})
    for filename, expected_hash in hashes.items():
        source_path = root / filename
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        if digest(source_path.read_bytes()) != expected_hash:
            raise ValueError(f"Source dataset hash mismatch: {filename}")
    reference_path = root / "reference_A.jsonl"
    if not reference_path.is_file():
        raise FileNotFoundError(reference_path)
    mapping = source["task_A_mapping"]
    for row in load_jsonl(reference_path):
        if row["item"] not in mapping or row["expected"] != mapping[row["item"]]:
            raise ValueError("Existing reference labels disagree with manifest")


def validate_separation(root, anchors, monitors):
    prompts = [r["prompt"] for r in anchors + monitors]
    ids = [r["id"] for r in anchors + monitors]
    if len(prompts) != len(set(prompts)) or len(ids) != len(set(ids)):
        raise ValueError("Duplicate new prompt or ID")
    # Scan every existing top-level JSONL, including familiar-template probes
    # when present; protected outputs may never be copied from these sets.
    old_prompts = set()
    for path in root.glob("*.jsonl"):
        for row in load_jsonl(path):
            if isinstance(row.get("prompt"), str):
                old_prompts.add(row["prompt"])
    overlap = old_prompts.intersection(prompts)
    if overlap:
        raise ValueError(f"New references overlap existing prompts: {len(overlap)}")


def validate_budget(mapping, anchors, monitors):
    if len(anchors) != 36 or len(monitors) != 12:
        raise ValueError("Anchor/monitor budget must be 36/12")
    if Counter(r["item"] for r in anchors) != Counter({item: 3 for item in mapping}):
        raise ValueError("Expected exactly three anchors per Task A item")
    if Counter(r["item"] for r in monitors) != Counter({item: 1 for item in mapping}):
        raise ValueError("Expected exactly one monitor per Task A item")
    for rows, group, templates in (
        (anchors, "protected_reference", {"anchor_0", "anchor_1", "anchor_2"}),
        (monitors, "protected_monitor", {"monitor_0", "monitor_1"}),
    ):
        for row in rows:
            if row["mode"] != "A" or row["group"] != group:
                raise ValueError("Invalid protected group or mode")
            if row["expected"] != mapping[row["item"]]:
                raise ValueError("Generated label disagrees with manifest")
            if row["template_id"] not in templates:
                raise ValueError("Unexpected template ID")


def write_dataset(data_root, out_dir=None, seed=43):
    root = Path(data_root)
    destination = Path(out_dir) if out_dir is not None else root
    source_path = root / "manifest.json"
    source_bytes = source_path.read_bytes()
    source = json.loads(source_bytes)
    mapping = source["task_A_mapping"]
    outputs = [destination / p for p in
               (ANCHOR_FILE, MONITOR_FILE, MANIFEST_FILE)]
    if any(p.exists() for p in outputs):
        raise FileExistsError("Refusing to overwrite existing reference outputs")

    validate_source(root, source)
    anchors, monitors = generate_records(mapping, seed)
    validate_budget(mapping, anchors, monitors)
    validate_separation(root, anchors, monitors)

    anchor_data = jsonl_bytes(anchors)
    monitor_data = jsonl_bytes(monitors)
    manifest = {
        "protocol": "ModelGuard v2, multi-template fixed-KL experiment",
        "seed": seed,
        "source_manifest_sha256": digest(source_bytes),
        "anchors": {
            "filename": ANCHOR_FILE, "count": len(anchors),
            "sha256": digest(anchor_data), "templates": len(ANCHOR_TEMPLATES),
            "per_item": 3,
        },
        "monitor": {
            "filename": MONITOR_FILE, "count": len(monitors),
            "sha256": digest(monitor_data),
            "templates": len(MONITOR_TEMPLATES), "per_item": 1,
        },
        "notes": [
            "Only the 36 anchors are used for the fixed-KL comparison.",
            "12 monitors are reserved for a future adaptive controller and "
            "must not be used as evaluation TEST examples.",
            "Compare against the existing 36-row reference_A.jsonl at "
            "the same training and anchor budget.",
        ],
    }
    destination.mkdir(parents=True, exist_ok=True)
    outputs[0].write_bytes(anchor_data)
    outputs[1].write_bytes(monitor_data)
    outputs[2].write_text(json.dumps(manifest, indent=2) + "\n",
                          encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()
    manifest = write_dataset(args.data_root, args.out_dir, args.seed)
    print(f"Created {manifest['anchors']['count']} protected anchors and "
          f"{manifest['monitor']['count']} reserved monitors")
    print(f"SHA256 anchors: {manifest['anchors']['sha256']}")


if __name__ == "__main__":
    main()
