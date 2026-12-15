"""Install a supplied split, or explicitly generate a random exploratory split.

python -m scripts.make_split --config configs/b0.yaml --from-file prepared_split.json
python -m scripts.make_split --config configs/smoke.yaml --random --n-val 6 --n-train 24

IDs are mask stems, without file extensions. Optional groups map every ID to its
original field ID, ensuring related crops cannot cross partitions.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from seg import config as C
from seg.data import development_pairs, find_pairs
from seg.signature import DEFAULT_SIZES, validate_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/b0.yaml")
    ap.add_argument("--n-val", type=int)
    ap.add_argument("--n-train", type=int)
    ap.add_argument("--n-test", type=int)
    ap.add_argument("--seed", type=int, default=2026)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--from-file", help="JSON with train, val and test ID lists")
    source.add_argument("--from-folders", action="store_true", help="use train_pool, val_pool and test as supplied")
    source.add_argument("--random", action="store_true", help="for smoke tests or exploratory runs only")
    ap.add_argument("--groups", help="optional JSON map of sample ID to original field ID")
    a = ap.parse_args()
    d = C.load(a.config)["data"]
    sizes = d.get("split_sizes", DEFAULT_SIZES)
    for part in DEFAULT_SIZES:
        n = getattr(a, "n_" + part)
        if n is not None and n != sizes[part]:
            ap.error(f"--n-{part} must agree with data.split_sizes ({sizes[part]})")
    root = Path(d["root"])
    training, validation = development_pairs(d)
    pool = [s for s, _, _ in training]
    val_ids = [s for s, _, _ in validation]
    # Only filenames are inspected here, never test images or masks.
    test = [s for s, _, _ in find_pairs(root, **d["test"])]
    if a.from_file:
        split = json.loads(Path(a.from_file).read_text())
    elif a.from_folders:
        if not val_ids:
            ap.error("--from-folders needs a separate data.val_pool in your config")
        split = {"train": pool, "val": val_ids, "test": test}
    else:
        if val_ids:
            ap.error("Separate validation directory configured. Use --from-folders.")
        rng = np.random.default_rng(a.seed)
        order = list(rng.permutation(pool))
        i, j = sizes["val"], sizes["val"] + sizes["train"]
        split = {"val": sorted(order[:i]), "train": sorted(order[i:j]),
                 "test": sorted(test), "seed": a.seed, "unused": sorted(order[j:])}
    if a.groups:
        groups = json.loads(Path(a.groups).read_text())
        if "groups" in split and split["groups"] != groups:
            ap.error("--groups conflicts with embedded groups")
        split["groups"] = groups
    if "groups" not in split:
        print("No original-field IDs supplied. Audit crop and mask variants for cross-split leakage.")
    validate_split(split, sizes)
    missing = ((set(split["train"]) - set(pool)) | (set(split["val"]) - set(val_ids or pool))
               | (set(split["test"]) - set(test)))
    if missing:
        ap.error(f"split names not found: {sorted(missing)[:5]}")
    out = Path(d["split_file"])
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(split, indent=1))
    tmp.replace(out)
    print(f"wrote {out}: train {len(split['train'])}, val {len(split['val'])}, test {len(split['test'])}"
          + (f", unused {len(split['unused'])}" if split.get("unused") else ""))


if __name__ == "__main__":
    main()
