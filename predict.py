import os
import pathlib
import logging
import argparse
import warnings

from src.utils import load_yaml_config
import src.models.baseline.predict as baseline

logging.basicConfig(level=logging.INFO, format="%(name)s - %(message)s")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict multimedia event extraction")
    parser.add_argument("--config", required=True, help="Path to the configuration file")
    parser.add_argument("--seed", type=int, required=False, help="Random seed for reproducibility")
    parser.add_argument("--pred_file", required=True, help="Path to the prediction file")
    parser.add_argument("--out_file", required=True, help="Path to the output file")
    parser.add_argument("--checkpoint", required=True, help="Path to the model checkpoint")
    parser.add_argument("--task", required=True, choices=["TED", "TAE", "VED", "VAE"])
    args = parser.parse_args()

    config = load_yaml_config(args.config, args=args)
    if args.seed is not None:
        config["seed"] = args.seed
        config["run"] = f"{config['run']}_seed_{args.seed}"

    cwd = pathlib.Path(os.getcwd())
    exp_dir = cwd / "experiments" / config["run"]
    ckpt_dir = exp_dir / "checkpoints"
    config["exp_dir"] = str(exp_dir)
    config["ckpt_dir"] = str(ckpt_dir)
    config["out_file"] = args.out_file
    config["checkpoint"] = ckpt_dir / args.checkpoint

    if args.task in "TED":
        config["datasets"]["ted_test_data"] = {
            **config["datasets"].get("ted_test_data", {})
        }
        config["datasets"]["ted_test_data"]["file_path"] = args.pred_file

    if args.task == "TAE":
        config["datasets"]["tae_test_data"] = {
            **config["datasets"].get("tae_test_data", {})
        }
        config["datasets"]["tae_test_data"]["file_path"] = args.pred_file

    if args.task in "VED":
        config["datasets"]["ved_test_data"] = {
            **config["datasets"].get("ved_test_data", {})
        }
        config["datasets"]["ved_test_data"]["file_path"] = args.pred_file

    if args.task == "VAE":
        config["datasets"]["vae_test_data"] = {
            **config["datasets"].get("vae_test_data", {})
        }
        config["datasets"]["vae_test_data"]["file_path"] = args.pred_file

    baseline.predict(config)