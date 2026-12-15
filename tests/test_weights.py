"""Small CPU-only weight fixtures. No training, real checkpoints, or network access."""
from contextlib import redirect_stdout
import hashlib
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from scripts import check_weights, worker
from seg import weights
from seg.execution import request_identity, write_json
from seg.model import build_model, load_encoder


def checkpoint(state):
    buf = BytesIO()
    torch.save(state, buf)
    return buf.getvalue()


class WeightTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, {"DP800_IMAGENET_DIR": str(self.root / "im"),
                                      "DP800_MICRONET_DIR": str(self.root / "micro")})
        env.start()
        self.addCleanup(env.stop)
        self.model = dict(arch="Unet", encoder="resnet34", encoder_weights="micronet")
        self.get_encoder = Mock(side_effect=lambda *a, **k: torch.nn.Linear(2, 1))
        self.create = Mock(side_effect=lambda *a, **k: SimpleNamespace(encoder=torch.nn.Linear(2, 1)))
        mock_smp = patch.dict(sys.modules, {
            "segmentation_models_pytorch": SimpleNamespace(create_model=self.create),
            "segmentation_models_pytorch.encoders": SimpleNamespace(get_encoder=self.get_encoder),
        })
        mock_smp.start()
        self.addCleanup(mock_smp.stop)

    def put(self, kind, use_wrapper=True):
        state = {"weight": torch.tensor([[2., 3.]]), "bias": torch.tensor([4.]),
                 "fc.weight": torch.ones(3, 5)}
        if use_wrapper:
            state = {"state_dict": {"module." + k: v for k, v in state.items()}}
        data = checkpoint(state)
        p = weights.weight_path("resnet34", kind)
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    def test_inventory_and_offline_load(self):
        kinds = ("imagenet", "micronet", "image-micronet")
        expected = {"resnet34:" + k: self.put(k, use_wrapper=k != "imagenet") for k in kinds}
        inv = check_weights.scan()
        self.assertEqual(inv, expected)
        for k in kinds:
            cfg = dict(model=dict(self.model, encoder_weights=k), weight_inventory=inv)
            model = build_model(cfg, 2)
            self.assertIsNone(self.create.call_args.kwargs["encoder_weights"])
            self.assertTrue(torch.equal(model.encoder.weight, torch.tensor([[2., 3.]])))
        self.assertTrue(all(call.kwargs["weights"] is None for call in self.get_encoder.call_args_list))

    def test_random_initialization_never_requests_pretrained_weights(self):
        build_model({"model": dict(self.model, encoder_weights="none")}, 2)
        self.assertIsNone(self.create.call_args.kwargs["encoder_weights"])
        self.get_encoder.assert_not_called()

    def test_reject_unsupported_unapproved_or_mismatched_pairs(self):
        inv = {"resnet34:micronet": "f" * 64}
        for e, k in (("resnet50", "micronet"), ("resnet34", "image-micronet"),
                     ("resnet34", "typo"), ("mit_b2", "micronet")):
            with self.subTest(encoder=e, kind=k), self.assertRaises(ValueError):
                build_model(dict(model=dict(self.model, encoder=e, encoder_weights=k), weight_inventory=inv), 2)
        self.create.assert_not_called()
        for bad in (None, [], {"resnet34:micronet": "bad"}, {"mit_b2:micronet": "a" * 64}):
            with self.assertRaises(ValueError):
                weights.validate_inventory(bad)
        with self.assertRaises(ValueError):
            weights.microscopynet_url("resnext101_32x8d", "micronet")

    def test_corruption_rejected_before_deserialization(self):
        digest = self.put("micronet")
        cfg = dict(model=self.model, weight_inventory={"resnet34:micronet": digest})
        p = weights.weight_path("resnet34", "micronet")
        p.write_bytes(b"partial")
        with patch.object(torch, "load") as reader:
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                build_model(cfg, 2)
            reader.assert_not_called()
        p.unlink()
        with self.assertRaises(FileNotFoundError):
            build_model(cfg, 2)

    def test_tensor_only_and_strict_compatibility(self):
        layer = torch.nn.Linear(2, 1)
        for bad in ({"weight": "wrong"}, {"weight": torch.full((1, 2), float("nan"))},
                    {"weight": torch.ones(1, 3)}, {"weight": torch.ones(1, 2)}):
            with self.assertRaises((ValueError, RuntimeError)):
                load_encoder(layer, checkpoint(bad))
        with patch.object(torch, "load", side_effect=ValueError("unsupported format")) as reader:
            with self.assertRaisesRegex(ValueError, "unsupported format"):
                load_encoder(layer, b"")
            reader.assert_called_once()
            self.assertTrue(reader.call_args.kwargs["weights_only"])
            self.assertEqual(reader.call_args.kwargs["map_location"], "cpu")

    def test_checked_config_preserves_comments_and_is_portable(self):
        path = self.root / "baseline.yaml"
        source = b"# frozen\r\nweight_inventory: {}  # keep\r\nmodel: {encoder_weights: none}\r\n"
        path.write_bytes(source)
        digest = self.put("micronet")
        inv = {"resnet34:micronet": digest}
        out = self.root / "weights.json"
        with patch.object(sys, "argv", ["check_weights", "--out", str(out), "--update-config", str(path)]), \
                redirect_stdout(StringIO()):
            check_weights.main()
        self.assertEqual(weights.load_inventory(out), inv)
        self.assertEqual(check_weights.check_config(path), inv)
        self.assertEqual(path.read_bytes(), source.replace(b"{}", json.dumps(inv).encode()))
        with self.assertRaises(ValueError):
            check_weights.update_config(path, {})
        self.assertEqual(check_weights.check_config(path), inv)

    def test_worker_stops_before_training_if_weights_unavailable(self):
        req = self.root / "runs" / "B2" / "it01" / "request.json"
        split = self.root / "split.json"
        write_json(split, {"train": ["a"], "val": ["b"], "test": ["c"]})
        cfg = dict(model=self.model, weight_inventory={"resnet34:micronet": "e" * 64},
                   data=dict(split_file=str(split), split_sizes=dict(train=1, val=1, test=1),
                             label_map={0: 0, 1: 1, 255: 255}, classes=["ferrite", "martensite"]))
        identity = request_identity(cfg, "B2", "it01")
        write_json(req, dict(identity, config=cfg))
        train = Mock(side_effect=AssertionError("unexpected training"))
        with patch.dict(sys.modules, {"seg.train": SimpleNamespace(run_candidate=train)}), \
                redirect_stdout(StringIO()):
            worker.execute(req)
        train.assert_not_called()
        result = json.loads(req.with_name("summary.json").read_text())
        self.assertEqual(result["status"], "failed")
        self.assertIn("FileNotFoundError", result["error"])
        self.assertFalse(req.with_name("worker.lock").exists())


if __name__ == "__main__":
    unittest.main()
