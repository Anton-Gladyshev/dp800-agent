"""Small offline exercise of the entire project. Runs only on generated data, never calls an LLM."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import sys
import importlib

from seg import config as C, ledger


def invoke(name, *args):
    original = sys.argv
    try:
        sys.argv = [name, *map(str, args)]
        importlib.import_module(name).main()
    finally:
        sys.argv = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", help="A new folder. Defaults to a unique folder under the project.")
    parser.add_argument("--architectures", "--unet", action="store_true", help="Also train all three ResNet-34 models on a tiny synthetic split")
    a = parser.parse_args()
    if a.out:
        root = Path(a.out)
        root.mkdir(parents=True, exist_ok=False)
    else:
        root = Path(tempfile.mkdtemp(prefix="smoke_", dir="."))
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MPLCONFIGDIR", str((root / "mpl").resolve()))
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    torch.set_num_threads(1)
    cfg = C.load("configs/smoke.yaml")
    cfg["data"].update(root=str(root / "images"), split_file=str(root / "split.json"))
    cfg_path, runs = root / "tiny.yaml", root / "runs"
    C.save(cfg, cfg_path)
    invoke("scripts.make_synthetic", "--out", root / "images", "--size", 96)
    invoke("scripts.make_split", "--config", cfg_path, "--random")
    invoke("scripts.inspect_data", "--config", cfg_path)
    common = ["--config", cfg_path, "--runs", runs]
    invoke("scripts.trial", *common, "--arm", "B0", "--tag", "baseline")
    invoke("scripts.trial", *common, "--arm", "B1", "--tag", "it01", "--set", "optim.lr=0.01",
           "--note", "Synthetic pipeline check")
    arms = ["B0", "B1", "B2", "B3", "B2-noLit"]
    for arm in arms[2:]:
        a_cfg = C.load("configs/smoke_agent.yaml")
        settings = C.load("configs/agent_" + arm.lower().replace("-nolit", "_nolit") + ".yaml")
        a_cfg.update(arm=arm, runs=str(runs), base_config=str(cfg_path), models=settings["models"],
                     literature=arm != "B2-noLit", backend="mock", iterations=1)
        ap = root / (arm + ".yaml")
        C.save(a_cfg, ap)
        invoke("agent.loop", "--agent-config", ap, "--stage")
        invoke("scripts.worker", runs / arm / "it01/request.json")
        invoke("agent.loop", "--agent-config", ap, "--stage", "--resume")
        if (runs / arm / "pending.json").exists():
            raise RuntimeError(f"{arm} did not finish")
    invoke("scripts.final_eval", "--runs", runs, "--arms", *arms)
    before = ledger.read(runs)
    invoke("scripts.final_eval", "--runs", runs, "--arms", *arms)
    if ledger.read(runs) != before or len([e for e in before if e["kind"] == "test_eval"]) != len(arms):
        raise RuntimeError("Repeat evaluation guard failed")
    invoke("scripts.report", "--runs", runs, "--out", root / "report")
    if a.architectures:
        cfg["model"] = dict(arch="Unet", encoder="resnet34", encoder_weights="none")
        cfg["data"]["synthetic"] = True
        cfg["seeds"] = [0]
        cfg["budget"].update(steps=2, val_every=2)
        cfg["input"]["scale"] = 0.5
        C.save(cfg, root / "unet.yaml")
        invoke("scripts.compare_architectures", "--config", root / "unet.yaml", "--runs", root / "unet_runs")
        invoke("scripts.final_eval", "--runs", root / "unet_runs", "--arms", "B0", "B1")
        invoke("scripts.report", "--runs", root / "unet_runs", "--out", root / "unet_report")
        r = json.loads((root / "unet_runs/B0/final_test/test_result.json").read_text())
        if not 0 <= r["test_miou_mean"] <= 1:
            raise RuntimeError("Invalid U-Net smoke result")
    print(f"PASS. Synthetic checks only. Results in {root}/report/report.md")


if __name__ == "__main__":
    main()
