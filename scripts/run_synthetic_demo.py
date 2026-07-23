from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from nesy_aif.demo import run_synthetic_demo


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the explicitly synthetic NeSy-AIF mechanism demo."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/demo.yaml"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    with args.config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    metrics = run_synthetic_demo(config, args.output)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

