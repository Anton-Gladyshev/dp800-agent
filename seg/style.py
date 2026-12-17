"""Unpaired CycleGAN style transfer: synthetic renders (domain A) -> real DP800 SEM look (domain B).

Follows the S3-type route of "Physics Informed Generative AI Enabling Labour Free Segmentation For
Microscopy Analysis" (arXiv 2602.01710): procedural / real-patch renders from seg.synth are translated
into the style of the real micrographs by an unpaired CycleGAN, and the exact synthetic masks are kept.
The real images come from the TRAINING split only; validation and test images are never read.

Compact plain-PyTorch implementation of Zhu et al. (2017): ResNet generator (6 residual blocks),
70x70 PatchGAN discriminator, LSGAN loss, cycle loss weight 10, identity loss weight 5,
Adam lr 2e-4 with betas (0.5, 0.999), an image pool of 50, grayscale 1-channel images, random crops.
Only the A->B generator is saved, with a JSON sidecar holding the parameters and its sha256.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

LAMBDA_CYCLE = 10.0
LAMBDA_IDENTITY = 5.0
LR = 2e-4
BETAS = (0.5, 0.999)
POOL_SIZE = 50


# ----------------------------------------------------------------------------------------- networks
class ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(ch, ch, 3), nn.InstanceNorm2d(ch), nn.ReLU(True),
            nn.ReflectionPad2d(1), nn.Conv2d(ch, ch, 3), nn.InstanceNorm2d(ch))

    def forward(self, x):
        return x + self.body(x)


class Generator(nn.Module):
    """ResNet generator (c7s1-ngf, d2ngf, d4ngf, R x n_blocks, u2ngf, ungf, c7s1-1, tanh).

    Two stride-2 stages, so any input whose sides are multiples of 4 maps to the same size."""

    def __init__(self, ngf: int = 64, n_blocks: int = 6, channels: int = 1):
        super().__init__()
        layers = [nn.ReflectionPad2d(3), nn.Conv2d(channels, ngf, 7), nn.InstanceNorm2d(ngf), nn.ReLU(True)]
        ch = ngf
        for _ in range(2):
            layers += [nn.Conv2d(ch, ch * 2, 3, 2, 1), nn.InstanceNorm2d(ch * 2), nn.ReLU(True)]
            ch *= 2
        layers += [ResBlock(ch) for _ in range(n_blocks)]
        for _ in range(2):
            layers += [nn.ConvTranspose2d(ch, ch // 2, 3, 2, 1, output_padding=1), nn.InstanceNorm2d(ch // 2),
                       nn.ReLU(True)]
            ch //= 2
        layers += [nn.ReflectionPad2d(3), nn.Conv2d(ch, channels, 7), nn.Tanh()]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class PatchDiscriminator(nn.Module):
    """70x70 PatchGAN: C64-C128-C256-C512 (4x4 convs, LeakyReLU 0.2, no norm on the first), 1-channel map."""

    def __init__(self, ndf: int = 64, channels: int = 1):
        super().__init__()
        layers = [nn.Conv2d(channels, ndf, 4, 2, 1), nn.LeakyReLU(0.2, True)]
        ch = ndf
        for stride in (2, 2, 1):
            layers += [nn.Conv2d(ch, ch * 2, 4, stride, 1), nn.InstanceNorm2d(ch * 2), nn.LeakyReLU(0.2, True)]
            ch *= 2
        layers += [nn.Conv2d(ch, 1, 4, 1, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ImagePool:
    """History of generated images (Shrivastava et al.): with probability 0.5 return an older fake."""

    def __init__(self, size: int, rng: np.random.Generator):
        self.size, self.rng, self.items = size, rng, []

    def query(self, images: torch.Tensor) -> torch.Tensor:
        if self.size <= 0:
            return images
        out = []
        for im in images.detach():
            im = im[None]
            if len(self.items) < self.size:
                self.items.append(im.clone())
                out.append(im)
            elif self.rng.random() < 0.5:
                j = int(self.rng.integers(len(self.items)))
                out.append(self.items[j].clone())
                self.items[j] = im.clone()
            else:
                out.append(im)
        return torch.cat(out, 0)


# --------------------------------------------------------------------------------------------- data
def _to_tensor(images: list[np.ndarray], device) -> torch.Tensor:
    x = np.stack(images).astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(x[:, None]).to(device)


def random_crop(img: np.ndarray, crop: int, rng: np.random.Generator) -> np.ndarray:
    """Random crop with reflect padding for small images, plus a random flip / 90-degree rotation."""
    h, w = img.shape
    if h < crop or w < crop:
        img = cv2.copyMakeBorder(img, 0, max(crop - h, 0), 0, max(crop - w, 0), cv2.BORDER_REFLECT_101)
        h, w = img.shape
    y, x = int(rng.integers(0, h - crop + 1)), int(rng.integers(0, w - crop + 1))
    out = img[y:y + crop, x:x + crop]
    if rng.random() < 0.5:
        out = out[:, ::-1]
    return np.ascontiguousarray(np.rot90(out, int(rng.integers(4))))


def real_train_samples(cfg: dict, scale: float):
    """The real DP800 TRAINING images at `scale` (validation and test are never loaded)."""
    from . import data
    from .signature import read_split
    d = cfg["data"]
    split = read_split(d)
    held_out = set(split["val"]) | set(split["test"])
    if held_out & set(split["train"]):
        raise ValueError("train split overlaps validation/test")
    training, _ = data.development_pairs(d)
    pool = {s: (ip, mp) for s, ip, mp in training}
    missing = set(split["train"]) - set(pool)
    if missing:
        raise ValueError(f"train split contains unavailable IDs: {sorted(missing)[:5]}")
    local = {**cfg, "input": {**cfg["input"], "scale": float(scale)}}
    return [data._load(s, *pool[s], local, training=True) for s in split["train"]]


# ------------------------------------------------------------------------------------------ helpers
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sidecar(path) -> Path:
    return Path(path).with_suffix(".json")


def load(path, device="cpu") -> Generator:
    """Load an A->B generator saved by train(). The sha256 in the JSON sidecar is checked if present."""
    path = Path(path)
    meta = {}
    if sidecar(path).exists():
        meta = json.loads(sidecar(path).read_text())
        want = meta.get("sha256")
        if want and _sha256(path) != want:
            raise ValueError(f"{path}: sha256 does not match {sidecar(path).name}")
    arch = meta.get("params", {})
    gen = Generator(int(arch.get("ngf", 64)), int(arch.get("n_blocks", 6)))
    gen.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return gen.to(device).eval()


@torch.no_grad()
def translate(gen: nn.Module, image: np.ndarray) -> np.ndarray:
    """Translate one whole uint8 grayscale image (fully convolutional). Returns uint8 of the same shape."""
    if image.ndim != 2:
        raise ValueError("translate expects a 2-D grayscale image")
    h, w = image.shape
    ph, pw = (-h) % 4, (-w) % 4
    mode = cv2.BORDER_REFLECT_101 if h > ph and w > pw else cv2.BORDER_REPLICATE
    padded = cv2.copyMakeBorder(image, 0, ph, 0, pw, mode) if ph or pw else image
    device = next(gen.parameters()).device
    was_training = gen.training
    gen.eval()
    y = gen(_to_tensor([padded], device))[0, 0, :h, :w]
    gen.train(was_training)
    return np.clip(np.rint((y.float().cpu().numpy() + 1.0) * 127.5), 0, 255).astype(np.uint8)


def triptych(synthetic: np.ndarray, translated: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """synthetic | translated | mask side by side, with a 4-pixel white gap."""
    gap = np.full((synthetic.shape[0], 4), 255, np.uint8)
    return np.concatenate([synthetic, gap, translated, gap, (mask == 1).astype(np.uint8) * 255], 1)


def _lr_lambda(steps: int):
    """Constant for the first half, then linear decay to zero (as in the CycleGAN schedule)."""
    half = max(steps // 2, 1)
    return lambda s: 1.0 if s < half else max(0.0, 1.0 - (s - half) / max(steps - half, 1))


# --------------------------------------------------------------------------------------------- train
def train(cfg_path_or_dict, out_path, steps: int = 20000, scale: float = 0.5, seed: int = 0, device: str = "cuda",
          *, crop: int = 256, batch_size: int = 1, ngf: int = 64, n_blocks: int = 6, synth_params: dict | None = None,
          log_every: int = 500, sample_every: int = 2000, n_samples: int = 2, log=print) -> dict:
    """Train an unpaired CycleGAN between seg.synth renders (A) and real training images (B).

    Saves the A->B generator state_dict at out_path and a JSON sidecar (params, sha256). Every
    `sample_every` steps (and at the end) writes synthetic | translated | mask triptychs next to it."""
    from . import config as C
    from . import data, synth
    from .signature import data_signature

    cfg = copy.deepcopy(C.load(cfg_path_or_dict) if isinstance(cfg_path_or_dict, (str, Path)) else cfg_path_or_dict)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    t0 = time.time()
    real = real_train_samples(cfg, scale)
    sp = {k: v for k, v in (synth_params or {}).items() if not k.startswith("style")}
    fake = synth.generate(sp, real, data.Sample, scale)   # default generator parameters unless overridden
    log(f"[style] domain A: {len(fake)} synthetic renders, domain B: {len(real)} real training images "
        f"(scale {scale}, {time.time() - t0:.0f}s)")
    a_imgs, b_imgs = [s.image for s in fake], [s.image for s in real]
    b_area = np.array([im.size for im in b_imgs], np.float64)
    b_p = b_area / b_area.sum()

    g_ab, g_ba = Generator(ngf, n_blocks).to(device), Generator(ngf, n_blocks).to(device)
    d_a, d_b = PatchDiscriminator().to(device), PatchDiscriminator().to(device)
    for m in (g_ab, g_ba, d_a, d_b):
        for layer in m.modules():
            if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.normal_(layer.weight, 0.0, 0.02)
                nn.init.zeros_(layer.bias)
    opt_g = torch.optim.Adam(list(g_ab.parameters()) + list(g_ba.parameters()), lr=LR, betas=BETAS)
    opt_d = torch.optim.Adam(list(d_a.parameters()) + list(d_b.parameters()), lr=LR, betas=BETAS)
    sched = [torch.optim.lr_scheduler.LambdaLR(o, _lr_lambda(steps)) for o in (opt_g, opt_d)]
    pool_a, pool_b = ImagePool(POOL_SIZE, rng), ImagePool(POOL_SIZE, rng)
    mse, l1 = nn.MSELoss(), nn.L1Loss()

    def gan(pred, real_label: bool):
        return mse(pred, torch.full_like(pred, 1.0 if real_label else 0.0))

    def save_samples(step: int):
        for k in range(min(n_samples, len(fake))):
            s = fake[k]
            im = triptych(s.image, translate(g_ab, s.image), s.mask)
            cv2.imwrite(str(out_path.parent / f"{out_path.stem}_sample{k}_step{step:06d}.png"), im)

    params = {"steps": int(steps), "scale": float(scale), "seed": int(seed), "crop": int(crop),
              "batch_size": int(batch_size), "ngf": int(ngf), "n_blocks": int(n_blocks),
              "lambda_cycle": LAMBDA_CYCLE, "lambda_identity": LAMBDA_IDENTITY, "lr": LR, "betas": list(BETAS),
              "pool_size": POOL_SIZE, "loss": "lsgan", "discriminator": "patchgan70",
              "synth_params": synth.params_with_defaults(sp), "n_domain_a": len(fake), "n_domain_b": len(real),
              "domain_b": "train split only", "input": {k: cfg["input"].get(k) for k in ("clahe",)},
              "config": str(cfg_path_or_dict) if isinstance(cfg_path_or_dict, (str, Path)) else None}
    try:
        params["data_signature"] = data_signature(cfg)
    except Exception:  # noqa: BLE001 - informational only
        params["data_signature"] = None

    running, n_run = {}, 0
    g_ab.train(), g_ba.train(), d_a.train(), d_b.train()
    for step in range(1, int(steps) + 1):
        ra = _to_tensor([random_crop(a_imgs[int(rng.integers(len(a_imgs)))], crop, rng) for _ in range(batch_size)],
                        device)
        rb = _to_tensor([random_crop(b_imgs[int(rng.choice(len(b_imgs), p=b_p))], crop, rng)
                         for _ in range(batch_size)], device)
        # Generators
        for d in (d_a, d_b):
            d.requires_grad_(False)
        fb, fa = g_ab(ra), g_ba(rb)
        loss_gan = gan(d_b(fb), True) + gan(d_a(fa), True)
        loss_cyc = l1(g_ba(fb), ra) + l1(g_ab(fa), rb)
        loss_idt = l1(g_ab(rb), rb) + l1(g_ba(ra), ra)
        loss_g = loss_gan + LAMBDA_CYCLE * loss_cyc + LAMBDA_IDENTITY * loss_idt
        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        opt_g.step()
        # Discriminators (on pooled fakes)
        for d in (d_a, d_b):
            d.requires_grad_(True)
        pb, pa = pool_b.query(fb), pool_a.query(fa)
        loss_db = 0.5 * (gan(d_b(rb), True) + gan(d_b(pb), False))
        loss_da = 0.5 * (gan(d_a(ra), True) + gan(d_a(pa), False))
        opt_d.zero_grad(set_to_none=True)
        (loss_da + loss_db).backward()
        opt_d.step()
        for s in sched:
            s.step()

        for k, v in (("G_gan", loss_gan), ("cycle", loss_cyc), ("identity", loss_idt), ("D_A", loss_da),
                     ("D_B", loss_db)):
            running[k] = running.get(k, 0.0) + float(v)
        n_run += 1
        if step % log_every == 0 or step == steps:
            msg = " ".join(f"{k} {v / n_run:.4f}" for k, v in running.items())
            log(f"[style] step {step}/{steps} {msg} lr {sched[0].get_last_lr()[0]:.2e} ({time.time() - t0:.0f}s)")
            running, n_run = {}, 0
        if sample_every and step % sample_every == 0 and step != steps:
            save_samples(step)

    g_ab.eval()
    torch.save({k: v.detach().cpu() for k, v in g_ab.state_dict().items()}, out_path)
    meta = {"kind": "cyclegan_a2b", "params": params, "sha256": _sha256(out_path),
            "paper": "arXiv 2602.01710 (S3-type CycleGAN refinement of synthetic micrographs)"}
    sidecar(out_path).write_text(json.dumps(meta, indent=1))
    save_samples(int(steps))
    log(f"[style] saved {out_path} (sha256 {meta['sha256'][:12]}) in {time.time() - t0:.0f}s")
    return meta
