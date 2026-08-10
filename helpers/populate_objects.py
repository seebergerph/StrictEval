import os
import json
import logging
import argparse
import pandas as pd
from tqdm import tqdm
from PIL import Image
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format="%(filename)s - %(message)s")
logger = logging.getLogger(__name__)


class YOLOObjectDetection:
    def __init__(self, weights):
        self.model = YOLO(weights)
        self.names = self.model.names

    def run(self, path):
        results = []
        for result in self.model(path, verbose=False):
            boxes = result.boxes.cpu()
            for xyxy, conf, cls in zip(boxes.xyxy, boxes.conf, boxes.cls):
                xyxy = tuple(xyxy.tolist())
                conf = float(conf)
                cls = self.names[int(cls)]
                results.append({"type": cls, "bbox": xyxy, "conf": conf})
        return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract object candidates from images")
    parser.add_argument("--in_file", type=str, required=True, help="Path to image dataset")
    parser.add_argument("--out_file", type=str, required=True, help="Path to output file")
    parser.add_argument("--image_dir", type=str, required=True, help="Path to image directory")
    parser.add_argument("--yolo_weights", type=str, required=True, help="Path to YOLO weights")
    parser.add_argument("--min_confidence", type=float, default=0.8, help="Min confidence for objects")
    args = parser.parse_args()

    model = YOLOObjectDetection(args.yolo_weights)

    with open(args.in_file, "r", encoding="utf-8") as fp:
        dataset = [json.loads(line) for line in fp]
    logger.info(f"Loaded image dataset with {len(dataset)} samples.")

    for sample in tqdm(dataset, total=len(dataset), desc="Populate with YOLO"):
        image_path = os.path.join(args.image_dir, sample["image"])
        pred_objects = model.run(image_path)
        pred_objects = [o for o in pred_objects if o["conf"] >= args.min_confidence]
        sample["objects"] = pred_objects

    logger.info(f"Saving predictions to {args.out_file}")
    pd.DataFrame(dataset).to_json(args.out_file, orient="records", lines=True)