from __future__ import annotations
import argparse
from src.utils.config import load_config
from src.utils.seed import set_seed
from src.data.preprocess import preprocess_synth

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))

    name = cfg["dataset"]["name"]
    if name == "synth":
        preprocess_synth(cfg)
    else:
        raise NotImplementedError("Add real dataset adapters in src/data/adapters.py and call them here.")

if __name__ == "__main__":
    main()
