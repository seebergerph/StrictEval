import os
import json
import logging
import argparse
import numpy as np

from src.utils import TaskType
from src.metrics import evaluate_ted, evaluate_tae
from src.metrics import evaluate_ved, evaluate_vae
from src.metrics import evaluate_med, evaluate_mae
from src.metrics import evaluate_vae_adjusted, evaluate_mae_adjusted

logging.basicConfig(level=logging.INFO, format="%(name)s - %(message)s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate multimedia event extraction")
    parser.add_argument("--tasks", nargs="+", help="Type of tasks to evaluate")
    parser.add_argument("--predictions_file", required=True, help="Path to the predictions file")
    parser.add_argument("--ground_truth_file", required=True, help="Path to the ground truth file")
    parser.add_argument("--out_file", required=False, help="Path to the output file")
    args = parser.parse_args()

    with open(args.predictions_file, "r") as fp:
        pred_data = [json.loads(line) for line in fp]

    with open(args.ground_truth_file, "r") as fp:
        gold_data = [json.loads(line) for line in fp]

    if args.out_file is not None:
        if os.path.exists(args.out_file):
            with open(args.out_file, "r") as fp:
                out_data = json.load(fp)
        else:
            out_data = {}

    print("Evaluation Results:")

    if TaskType.TEXT_ED in args.tasks:
        scores = evaluate_ted(preds=pred_data, golds=gold_data)
        print("TED | " + " | ".join(f"{k} {v:.2f}" for k, v in scores.items()))
        if args.out_file is not None:
            out_data["TED"] = scores

    if TaskType.TEXT_EAE in args.tasks:
        scores = evaluate_tae(preds=pred_data, golds=gold_data)
        print("TAE | " + " | ".join(f"{k} {v:.2f}" for k, v in scores.items()))
        if args.out_file is not None:
            out_data["TAE"] = scores


    if TaskType.VISION_ED in args.tasks:
        scores = evaluate_ved(preds=pred_data, golds=gold_data)
        print("VED | " + " | ".join(f"{k} {v:.2f}" for k, v in scores.items()))
        if args.out_file is not None:
            out_data["VED"] = scores

    if TaskType.VISION_EAE in args.tasks:
        scores = evaluate_vae(preds=pred_data, golds=gold_data, iou=0.5)
        print("VAE | " + " | ".join(f"{k} {v:.2f}" for k, v in scores.items()))
        if args.out_file is not None:
            out_data["VAE"] = scores

        scores = evaluate_vae_adjusted(preds=pred_data, golds=gold_data, iou=0.5)
        print("VAE (adjusted) | " + " | ".join(f"{k} {v:.2f}" for k, v in scores.items()))
        if args.out_file is not None:
            out_data["VAE (adjusted)"] = scores


    if "MEE" in args.tasks:
        scores = evaluate_med(multimedia_preds=pred_data, multimedia_golds=gold_data)
        print("MED | " + " | ".join(f"{k} {v:.2f}" for k, v in scores.items()))
        if args.out_file is not None:
            out_data["MED"] = scores

        scores = evaluate_mae(multimedia_preds=pred_data, multimedia_golds=gold_data, iou=0.5)
        print("MAE | " + " | ".join(f"{k} {v:.2f}" for k, v in scores.items()))
        if args.out_file is not None:
            out_data["MAE"] = scores

        scores = evaluate_mae_adjusted(multimedia_preds=pred_data, multimedia_golds=gold_data, iou=0.5)
        print("MAE (adjusted) | " + " | ".join(f"{k} {v:.2f}" for k, v in scores.items()))
        if args.out_file is not None:
            out_data["MAE (adjusted)"] = scores


    def to_json_safe(obj):
        if isinstance(obj, dict):
            return {k: to_json_safe(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [to_json_safe(v) for v in obj]
        elif isinstance(obj, tuple):
            return [to_json_safe(v) for v in obj]
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        else:
            return obj


    if args.out_file is not None:
        with open(args.out_file, "w") as fp:
            json.dump(to_json_safe(out_data), fp, indent=4)