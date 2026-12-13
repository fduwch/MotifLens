"""Run the training entry point against a small graph, including argument checks."""
import contextlib
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.check_results import verify_csv

from scripts import make_synthetic_dataset, train_motiflens


class TrainingCliTest(unittest.TestCase):
    def test_rank_replay_requires_exact_target_set(self):
        from scripts.rank_cards import export, records
        with TemporaryDirectory() as folder:
            file = Path(folder) / "test.jsonl"
            file.write_text('{"target_id":"n2"}\n' * 2, encoding="utf-8")
            with self.assertRaises(ValueError):
                records(file)
            with self.assertRaises(ValueError):
                export({"n2": {}}, {"n3": {}}, file)

    def test_verify_csv_accepts_only_line_ending_changes(self):
        data = b"seed,f1\r\n42,0.5\r\n"
        meta = {"bytes": len(data), "sha256": sha256(data).hexdigest()}
        self.assertEqual(verify_csv(data.replace(b"\r", b""), meta), "CRLF")
        with self.assertRaises(ValueError):
            verify_csv(data.replace(b"0.5", b"0.6"), meta)

    def test_train_from_graph_with_supplied_split_column(self):
        with TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            root = Path(folder)
            with patch.object(sys, "argv", ["synthetic", "--out", folder, "--nodes", "200", "--fraud", "30"]):
                make_synthetic_dataset.main()
            argv = ["train", "--data", folder, "--out", folder, "--keep", "none",
                    "--epochs", "1", "--device", "cpu", "--seed", "43"]
            with patch.object(sys, "argv", argv), patch.object(
                train_motiflens, "load_graph", wraps=train_motiflens.load_graph
            ) as loader:
                train_motiflens.main()
            self.assertFalse(loader.call_args.kwargs["use_split_column"])
            metrics = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["seed"], 43)
            self.assertEqual(metrics["best_epoch"], 1)
            for key in ("f1", "ap"):
                self.assertTrue(0 <= metrics[key] <= 1)

    def test_missing_evidence_cannot_silently_disable_a_branch(self):
        for arm in ("all", "rule", "llm"):
            with self.subTest(arm=arm), TemporaryDirectory() as folder:
                args = ["train", "--data", folder, "--out", folder, "--keep", arm]
                with patch.object(sys, "argv", args), contextlib.redirect_stderr(io.StringIO()) as err:
                    with self.assertRaises(SystemExit) as raised:
                        train_motiflens.main()
                self.assertEqual(raised.exception.code, 2)
                self.assertIn("-evidence is required", err.getvalue())
                self.assertFalse((Path(folder) / "metrics.json").exists())

