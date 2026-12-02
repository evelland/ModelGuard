"""Minimal CLI over the same contracts as the API. No paid calls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .contracts import InputError, SkillInput, inspect, plan


def main(argv=None):
    parser = argparse.ArgumentParser(prog="modelguard", description="ModelGuard (research preview)")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "plan"):
        cmd = sub.add_parser(name, help=f"{name} a skill or harness; no model calls")
        group = cmd.add_mutually_exclusive_group(required=True)
        group.add_argument("skill_file", nargs="?", help="Path to SKILL.md")
        group.add_argument("--harness", help="Natural-language harness description")
        cmd.add_argument("--method", choices=("auto", "prompt", "lora", "weightspace"), default="auto")
    serve = sub.add_parser("serve", help="Start local API and demo web page")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args(argv)
    if args.command == "serve":
        from .api import serve as start
        start(args.host, args.port)
        return 0
    try:
        if args.harness is not None:
            request = SkillInput(args.harness, kind="harness", method=args.method)
        else:
            request = SkillInput(Path(args.skill_file).read_text(encoding="utf-8"),
                                 kind="skill", method=args.method)
        output = inspect(request) if args.command == "inspect" else plan(request)
    except (InputError, OSError, UnicodeError) as exc:
        parser.error(str(exc))
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
