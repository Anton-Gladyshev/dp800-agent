"""Offline U-Net variants with random ResNet34 initialization, no weight downloads."""
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

import torch

from seg.attention import AttentionGate
from seg.model import build_model


def make(arch):
    cfg = {"model": {"arch": arch, "encoder": "resnet34", "encoder_weights": "none"}}
    return build_model(cfg, 2).eval()


@unittest.skipUnless(find_spec("segmentation_models_pytorch"), "Install SMP 0.5 to test production models")
class ArchitectureTests(unittest.TestCase):
    def test_unetplusplus_and_attention_checkpoint_roundtrip(self):
        x = torch.randn(1, 3, 32, 64)
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            for arch in ("UnetPlusPlus", "AttentionUnet"):
                with self.subTest(arch=arch):
                    model = make(arch)
                    out = model(x)
                    self.assertEqual(out.shape, (1, 2, 32, 64))
                    self.assertTrue(torch.isfinite(out).all())
                    path = Path(tmp) / "weights.pt"
                    torch.save({"state": model.state_dict(), "stats": None}, path)
                    del model
                    restored = make(arch)
                    restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state"])
                    torch.testing.assert_close(restored(x), out, rtol=0, atol=0)
                    del restored

    def test_all_resnet_skips_have_trainable_decoder_conditioned_attention(self):
        torch.manual_seed(42)
        model = make("AttentionUnet")
        gates = [m for m in model.modules() if isinstance(m, AttentionGate)]
        self.assertEqual(len(gates), 4)
        # Odd dimensions exercise explicit alignment to each native skip resolution.
        out = model(torch.randn(1, 3, 33, 65))
        self.assertEqual(out.shape, (1, 2, 33, 65))
        out.square().mean().backward()
        for gate in gates:
            for proj in (gate.skip_projection, gate.decoder_projection, gate.score):
                grad = proj.weight.grad
                self.assertIsNotNone(grad)
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(grad.abs().sum().item(), 0.)

    def test_original_unet_weights_unchanged(self):
        torch.manual_seed(7)
        base = make("Unet").state_dict()
        torch.manual_seed(7)
        gated = make("AttentionUnet").state_dict()
        self.assertTrue(base.keys() <= gated.keys())
        self.assertTrue(all(k.startswith("decoder.gates.") for k in gated.keys() - base.keys()))
        for key in base:
            self.assertTrue(torch.equal(base[key], gated[key]), key)


if __name__ == "__main__":
    unittest.main()
