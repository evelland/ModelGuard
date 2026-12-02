import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

from modelguard.contracts import InputError, SkillInput, inspect, plan
from modelguard.cli import main


class PlatformTests(unittest.TestCase):
    def test_skill_and_harness(self):
        item = SkillInput("---\nname: patch-review\n---\n# Review\nInspect changes.")
        result = inspect(item)
        self.assertEqual(result["name"], "patch-review")
        self.assertEqual(result["status"], "inspected_only")
        self.assertEqual(len(result["source_sha256"]), 64)
        self.assertEqual(plan(item)["steps"][-1]["status"], "not_started")
        self.assertTrue(plan(item)["approval_gates"])
        harness = inspect(SkillInput("Route urgent incidents", kind="harness"))
        self.assertEqual(harness["source_kind"], "harness")

    def test_reject_bad_input(self):
        with self.assertRaises(InputError):
            SkillInput("")
        with self.assertRaises(InputError):
            SkillInput("ok", method="impossible")
        with self.assertRaises(InputError):
            SkillInput("x" * 80_001)

    def test_cli_uses_contracts(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "SKILL.md"
            path.write_text("# Example\nAlways classify messages.")
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(["plan", str(path)]), 0)
            obj = json.loads(output.getvalue())
            self.assertEqual(obj["status"], "plan_only")
            self.assertEqual(obj["name"], "Example")


if __name__ == "__main__":
    unittest.main()
