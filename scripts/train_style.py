"""Train the CycleGAN that gives seg.synth renders the look of real DP800 SEM images (seg/style.py).

Domain A: synthetic renders from seg.synth (default parameters at --scale).
Domain B: real images of the TRAINING split only (validation and test are never read).

python -m scripts.train_style --config configs/line1_best.yaml \
    --out data/external/style/cyclegan_<tag>.pt --steps 20000 --scale 0.5

Saves the A->B generator, a JSON sidecar (parameters, sha256) and synthetic | translated | mask
triptychs (PNG) next to the weights every --sample-every steps. Requires CUDA unless --cpu-smoke.
Use the weights with synthetic.style: cyclegan by setting DP800_STYLE_WEIGHTS=<path>, or place them at
$DP800_RESOURCE_DIR/style/cyclegan.pt (or set synthetic.style_weights relative to DP800_RESOURCE_DIR).
"""
from __future__ import annotations

import argparse
import sys


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="training config with the DP800 data section")
    ap.add_argument("--out", required=True, help="output .pt path for the A->B generator")
    ap.add_argument("--steps", type=int, default=None, help="training steps (default 20000, 5 with --cpu-smoke)")
    ap.add_argument("--scale", type=float, default=0.5, help="input scale of both domains (match input.scale)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--crop", type=int, default=None, help="random crop size (default 256, 64 with --cpu-smoke)")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--ngf", type=int, default=None, help="generator width (default 64, 8 with --cpu-smoke)")
    ap.add_argument("--blocks", type=int, default=None, help="residual blocks (default 6, 2 with --cpu-smoke)")
    ap.add_argument("--synth-n", type=int, default=None, help="number of synthetic renders (default: generator default)")
    ap.add_argument("--synth-size", type=int, default=None, help="synthetic render size in native pixels")
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--sample-every", type=int, default=2000)
    ap.add_argument("--cpu-smoke", action="store_true", help="tiny CPU run for testing the pipeline")
    return ap.parse_args(argv)


def main(argv=None) -> dict:
    a = parse(argv)
    import torch
    from seg import style

    smoke = a.cpu_smoke
    threads = torch.get_num_threads()
    if smoke:
        device = "cpu"
    elif not torch.cuda.is_available():
        sys.exit("train_style needs a CUDA GPU (use --cpu-smoke for a tiny CPU test run)")
    else:
        device = "cuda"
    synth_params = {}
    if a.synth_n is not None:
        synth_params["n_images"] = a.synth_n
    elif smoke:
        synth_params["n_images"] = 4
    if a.synth_size is not None:
        synth_params["size"] = a.synth_size
    elif smoke:
        synth_params["size"] = 128
    pick = lambda v, full, tiny: v if v is not None else (tiny if smoke else full)  # noqa: E731
    if smoke:
        torch.set_num_threads(1)  # tiny tensors: many threads only add overhead on shared nodes
    try:
        return style.train(a.config, a.out, steps=pick(a.steps, 20000, 5), scale=a.scale, seed=a.seed,
                           device=device, crop=pick(a.crop, 256, 64), batch_size=a.batch_size,
                           ngf=pick(a.ngf, 64, 8), n_blocks=pick(a.blocks, 6, 2), synth_params=synth_params,
                           log_every=a.log_every, sample_every=a.sample_every, log=lambda m: print(m, flush=True))
    finally:
        torch.set_num_threads(threads)


if __name__ == "__main__":
    main()
