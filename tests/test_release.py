"""CPU checks run without a model or network access."""

import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import cli
import model


class ReleaseTests(unittest.TestCase):
    def test_timing(self):
        log = "cold prefill 99 tokens 2.0 sec\n" + "".join(
            f"generated 100 time {t} eos 1\n" for t in [100, 12, 10]
        )
        with self.assertRaises(ValueError):
            cli.summarize(log, 2)
        result = cli.summarize(log + "all samples matched", 2)
        self.assertAlmostEqual(result["pooled_tps"], 200 / 22)
        self.assertEqual(result["context"], 99)

    def test_inconsistent_runs(self):
        with self.assertRaises(ValueError):
            cli.summarize(
                "cold prefill 99 tokens 2.0 sec\ngenerated 2 time 1 eos 1\ngenerated 1 time 1 eos 1\nall samples matched",
                1,
            )

    def test_retiring_residency(self):
        with (
            patch.object(cli, "memory", side_effect=[54, 111, 235]),
            patch.object(cli.time, "sleep") as sleep,
        ):
            cli.wait_for_memory()
            self.assertEqual(sleep.call_count, 2)
        with (
            patch.object(cli, "memory", return_value=77),
            patch.object(cli.time, "sleep") as sleep,
        ):
            with self.assertRaises(ValueError):
                cli.wait_for_memory()
            self.assertEqual(sleep.call_count, 15)

    def test_config(self):
        self.assertEqual(
            len([n for n in model.FILES if n.endswith(".safetensors")]), 82
        )
        self.assertEqual(len(model.LOCK["derived"]), 43 * 3)

    def test_import(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "a.safetensors"
            h = json.dumps({"language_model.test": {"data_offsets": [0, 3]}}).encode()
            f.write_bytes(struct.pack("<Q", len(h)) + h + b"xyz")
            meta = {
                "header": len(h),
                "size": f.stat().st_size,
                "header_sha256": hashlib.sha256(h).hexdigest(),
            }
            self.assertEqual(
                model.load_header(f, meta)["test"], [str(f), len(h) + 8, 3]
            )
            f.write_bytes(struct.pack("<Q", len(h)) + b" " * len(h) + b"xyz")
            with self.assertRaises(ValueError):
                model.load_header(f, meta)

    def test_no_network_offline(self):
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(model.subprocess, "run") as run,
        ):
            with self.assertRaisesRegex(ValueError, "missing files"):
                model.inventory(Path(td))
            run.assert_not_called()

    def test_partial_download(self):
        payload = b"sample"
        meta = {"size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(model.subprocess, "run") as run,
        ):
            f = Path(td) / "config.json"
            part = Path(str(f) + ".ds1214.part")
            part.write_bytes(b"sa")

            def resume(cmd, check):
                self.assertIn("--continue-at", cmd)
                self.assertIn("50000000", cmd)
                self.assertIn(model.LOCK["revision"], cmd[-1])
                self.assertTrue(check)
                with part.open("ab") as stream:
                    stream.write(b"mple")

            run.side_effect = resume
            model.download(f, f.name, meta, 50)
            self.assertEqual(f.read_bytes(), payload)
            self.assertFalse(part.exists())
            with self.assertRaises(ValueError):
                model.download(f, f.name, meta, 50)

    def test_corrupt_download_never_promoted(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "test"
            Path(str(f) + ".ds1214.part").write_bytes(b"BAD")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                model.download(f, f.name, {"size": 3, "sha256": "0" * 64}, 0)
            self.assertFalse(f.exists())
