"""Offline tests for the ModelGuard v2 multi-template reference generator."""
import json
from pathlib import Path
import tempfile
import unittest

try:
    from prototype import sequential_anchors as a
    from prototype.sequential_data import generate, write_files
    from prototype.sequential_kl import anchor_examples
    from prototype.sequential_replay import mode_of
except ModuleNotFoundError:
    import sequential_anchors as a
    from sequential_data import generate, write_files
    from sequential_kl import anchor_examples
    from sequential_replay import mode_of


class AnchorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "source"
        files, manifest = generate(seed=43)
        write_files(self.root, files, manifest)
        self.mapping = manifest["task_A_mapping"]

    def test_deterministic_balanced_and_compatible(self):
        x, xm = a.generate_records(self.mapping, seed=43)
        y, ym = a.generate_records(self.mapping, seed=43)
        self.assertEqual(x, y)
        self.assertEqual(xm, ym)
        a.validate_budget(self.mapping, x, xm)
        a.validate_separation(self.root, x, xm)
        self.assertEqual(len(x), 36)
        self.assertEqual(len(xm), 12)
        self.assertEqual(len({r["prompt"] for r in x + xm}), 48)
        self.assertEqual(len(anchor_examples(x)), 36)
        self.assertTrue(all(mode_of(r["prompt"]) == "A" for r in x + xm))
        for item in self.mapping:
            self.assertEqual(
                {r["template_id"] for r in x if r["item"] == item},
                {"anchor_0", "anchor_1", "anchor_2"})

    def test_different_seeds_change_prompts_not_labels(self):
        x, _ = a.generate_records(self.mapping, seed=43)
        y, _ = a.generate_records(self.mapping, seed=44)
        self.assertNotEqual({r["prompt"] for r in x}, {r["prompt"] for r in y})
        self.assertEqual(
            {(r["item"], r["expected"], r["template_id"]) for r in x},
            {(r["item"], r["expected"], r["template_id"]) for r in y})

    def test_creates_hashes_and_does_not_overwrite(self):
        out = self.root / "new_reference"
        manifest = a.write_dataset(self.root, out, seed=43)
        self.assertEqual(manifest["anchors"]["count"], 36)
        self.assertEqual(manifest["monitor"]["count"], 12)
        self.assertEqual(
            a.digest((out / a.ANCHOR_FILE).read_bytes()),
            manifest["anchors"]["sha256"])
        self.assertEqual(
            a.digest((out / a.MONITOR_FILE).read_bytes()),
            manifest["monitor"]["sha256"])
        self.assertEqual(len(a.load_jsonl(out / a.ANCHOR_FILE)), 36)
        with self.assertRaises(FileExistsError):
            a.write_dataset(self.root, out, seed=43)

    def test_corrupted_source_hash_rejected(self):
        path = self.root / "train_A.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write('{"prompt":"tampered"}\n')
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            a.write_dataset(self.root)

    def test_source_label_disagreement_rejected(self):
        path = self.root / "reference_A.jsonl"
        lines = path.read_text().splitlines()
        row = json.loads(lines[0])
        row["expected"] = "WRONG"
        lines[0] = json.dumps(row)
        path.write_text("\n".join(lines) + "\n")
        # Source hash check detects tampering first; the label check also
        # works if the tampered file's hash were maliciously updated.
        source_file = self.root / "manifest.json"
        manifest = json.loads(source_file.read_text())
        manifest["sha256"]["reference_A.jsonl"] = a.digest(path.read_bytes())
        source_file.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "labels disagree"):
            a.write_dataset(self.root)

    def test_existing_probe_overlap_rejected(self):
        x, xm = a.generate_records(self.mapping, 43)
        with (self.root / "probe_A.jsonl").open("w") as f:
            f.write(json.dumps({"prompt": x[0]["prompt"]}) + "\n")
        with self.assertRaisesRegex(ValueError, "overlap"):
            a.validate_separation(self.root, x, xm)

    def test_wrong_budget_rejected(self):
        x, xm = a.generate_records(self.mapping, 43)
        with self.assertRaisesRegex(ValueError, "budget"):
            a.validate_budget(self.mapping, x[:-1], xm)


if __name__ == "__main__":
    unittest.main()
