import argparse
import importlib.util
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATASETS = {"YooChoose": "yc", "KuaiRec": "ks", "Zhihu": "zhihu"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()
    dataset = DATASETS[arguments.dataset]
    config = ROOT / "configs" / f"{arguments.dataset}.json"
    for split in ("train", "val", "test"):
        if arguments.smoke and split == "test":
            continue
        if not (ROOT / "data" / dataset / f"{split}.npz").exists():
            parser.error(f"Missing data/{dataset}/{split}.npz")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "4"
    sys.path.insert(0, str(ROOT))
    script = ROOT / "runners" / f"{arguments.dataset}.py"
    specification = importlib.util.spec_from_file_location("tarec_runner", script)
    implementation = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(implementation)
    implementation.ROOT = ROOT
    trial = "smoke" if arguments.smoke else f"final/tarec/{dataset}"
    sys.argv = [str(script), "--method", "tarec", "--dataset", dataset, "--seed", str(arguments.seed),
                "--trial", trial, "--config-file", str(config)]
    if arguments.smoke:
        sys.argv.extend(["--smoke", "--validation-only"])
    implementation.main()


if __name__ == "__main__":
    main()
