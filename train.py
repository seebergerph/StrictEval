import os
import pathlib
import logging
import argparse
import warnings

from src.utils import load_yaml_config
from src.utils import seed_everything
import src.models.baseline.train as baseline

logging.basicConfig(level=logging.INFO, format="%(name)s - %(message)s")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train multimedia event extraction baseline")
    parser.add_argument("--config", default="config/ted_baseline.yaml", help="Path to the configuration file")
    parser.add_argument("--seed", type=int, required=False, help="Random seed for reproducibility")
    args = parser.parse_args()

    config = load_yaml_config(args.config, args=args)
    if args.seed is not None:
        config["seed"] = args.seed
        config["run"] = f"{config['run']}_seed_{args.seed}"

    cwd = pathlib.Path(os.getcwd())
    exp_dir = cwd / "experiments" / config["run"]       
    exp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = exp_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    config["exp_dir"] = str(exp_dir)
    config["ckpt_dir"] = str(ckpt_dir)
    seed_everything(config["seed"])
    
    baseline.train(config)