"""Strict paired evaluation of agent specializations. Python stdlib only.

Input cases JSONL: {"id": ..., "split": "dev"|"test", "family": ...}
Input results JSONL: {"id": ..., "variant": ..., "ok": bool,
                     "seconds": nonnegative number, "cost_usd": nonnegative number}
Results must cover exactly the same task IDs for each variant on the requested split.
"""
import argparse
import json
import math
from pathlib import Path


def load(path):
    out = []
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if line.strip():
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{number} is not an object")
            out.append(value)
    if not out:
        raise ValueError(f"Empty file: {path}")
    return out


def evaluate(cases, results, baseline="general", split="dev", min_baseline=0.8,
             max_drop=0.02, min_savings=0.2):
    if split not in ("dev", "test"):
        raise ValueError("split must be dev or test")
    selected = [c for c in cases if c.get("split") == split]
    ids = [c.get("id") for c in selected]
    if not ids or any(not isinstance(i, str) or not i for i in ids) or len(ids) != len(set(ids)):
        raise ValueError("Missing or duplicate selected case IDs")
    if len([c.get("id") for c in cases]) != len({c.get("id") for c in cases}):
        raise ValueError("Case IDs must be unique across all splits")
    wanted = set(ids)
    known = {c["id"] for c in cases}
    by_variant = {}
    for r in results:
        name, case_id = r.get("variant"), r.get("id")
        if not isinstance(name, str) or not name or not isinstance(case_id, str):
            raise ValueError("Missing variant or ID")
        if not isinstance(r.get("ok"), bool):
            raise ValueError("ok must be a boolean, not an inferred score")
        for field in ("seconds", "cost_usd"):
            number = r.get(field)
            if isinstance(number, bool) or not isinstance(number, (float, int)) or not math.isfinite(number) or number < 0:
                raise ValueError(f"Invalid {field}: {number}")
        if case_id not in wanted:
            if case_id in known:
                continue  # other split is not read or scored
            raise ValueError(f"Unknown case ID: {case_id}")
        bucket = by_variant.setdefault(name, {})
        if case_id in bucket:
            raise ValueError(f"Duplicate result: {name}/{case_id}")
        bucket[case_id] = r
    if baseline not in by_variant or len(by_variant) < 2:
        raise ValueError("Expected baseline and at least one candidate")
    for name, rows in by_variant.items():
        if set(rows) != wanted:
            raise ValueError(f"{name}: missing or unexpected case IDs: {sorted(wanted ^ set(rows))}")

    def stats(rows):
        values = list(rows.values())
        return {"success": sum(v["ok"] for v in values) / len(values),
                "successes": sum(v["ok"] for v in values),
                "seconds_total": round(sum(v["seconds"] for v in values), 4),
                "cost_usd_total": round(sum(v["cost_usd"] for v in values), 6)}

    metrics = {name: stats(rows) for name, rows in by_variant.items()}
    base = metrics[baseline]
    valid = base["success"] >= min_baseline
    comparisons = {}
    for name, rows in by_variant.items():
        if name == baseline:
            continue
        b = by_variant[baseline]
        regressions = sum(b[i]["ok"] and not rows[i]["ok"] for i in wanted)
        gains = sum(not b[i]["ok"] and rows[i]["ok"] for i in wanted)
        m = metrics[name]
        raw_base_cost = sum(v["cost_usd"] for v in b.values())
        raw_candidate_cost = sum(v["cost_usd"] for v in rows.values())
        savings = 1 - raw_candidate_cost / raw_base_cost if raw_base_cost > 0 else None
        base_seconds = sum(v["seconds"] for v in b.values())
        candidate_seconds = sum(v["seconds"] for v in rows.values())
        speedup = 1 - candidate_seconds / base_seconds if base_seconds > 0 else None
        primary_savings = savings if savings is not None else speedup
        comparisons[name] = {
            "regressions": regressions, "gains": gains,
            "success_delta": round(m["success"] - base["success"], 6),
            "cost_savings": None if savings is None else round(savings, 6),
            "time_savings": None if speedup is None else round(speedup, 6),
            "status": ("invalid_baseline" if not valid else
                       "no_measurable_cost_or_time" if primary_savings is None else
                       "meets_dev_thresholds" if m["success"] >= base["success"] - max_drop
                       and primary_savings >= min_savings else "does_not_meet_thresholds"),
        }
    return {"split": split, "n": len(wanted), "baseline": baseline,
            "valid_baseline": valid, "metrics": metrics,
            "comparisons": comparisons,
            "note": "Diagnostic comparison only; no statistical claim or automatic deployment."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--baseline", default="general")
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    a = p.parse_args()
    output = evaluate(load(a.cases), load(a.results), a.baseline, a.split)
    target = Path(a.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"valid_baseline": output["valid_baseline"],
                      "comparisons": output["comparisons"]}, indent=2))
    if not output["valid_baseline"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
