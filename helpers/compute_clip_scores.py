import os
import json
import torch
import logging
import pathlib
import argparse
import torch.nn as nn
from tqdm import tqdm
from PIL import Image
from torch.utils.data import Dataset
from transformers import CLIPModel, AutoProcessor

logging.basicConfig(level=logging.INFO, format="%(filename)s - %(message)s")
logger = logging.getLogger(__name__)


class ArticleDataset(Dataset):
    def __init__(self, file_path, image_dir):
        with open(file_path, "r") as fp:
            self.dataset = [json.loads(line) for line in fp]
        self.docs, skipped_images = {}, set()

        self.instances = []
        for item in self.dataset:
            did = item["doc_id"]
            sid = item["wnd_id"]

            if not did in self.docs:
                self.docs[did] = {"sids": {}, "iids": {}}
            self.docs[did]["sids"][sid] = item["text"]

            for iid in item["images"]:
                image_path = os.path.join(image_dir, iid)
                if not pathlib.Path(image_path).is_file():
                    skipped_images.add(iid)
                    continue
                self.docs[did]["iids"][iid] = image_path

        total_docs = len(self.docs)
        total_texts = sum(len(item["sids"]) for item in self.docs.values())
        total_images = sum(len(item["iids"]) for item in self.docs.values())

        logger.info(f"Skipped {len(skipped_images)} missing images")
        logger.info(f"Docs: {total_docs} | Texts: {total_texts} | Images: {total_images}")

    def __len__(self):
        return len(self.docs)

    def __getitem__(self, idx):
        did = list(self.docs.keys())[idx]
        return did, self.docs[did]
    

class CLIPScorer(nn.Module):
    def __init__(self, model_name):
        super(CLIPScorer, self).__init__()
        self.model = CLIPModel.from_pretrained(model_name)

    def forward(self, inputs):
        return self.model(**inputs)
    
    @torch.no_grad()
    def predict(self, inputs):
        outputs = self.model(**inputs)
        scores = outputs.logits_per_text
        return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute coreference scores between texts and images")
    parser.add_argument("--in_file", type=str, required=True, help="Path to the input file")
    parser.add_argument("--out_file", type=str, required=True, help="Path to the output file")
    parser.add_argument("--image_dir", type=str, required=True, help="Path to the image directory")
    parser.add_argument("--clip_weights", type=str, required=True, help="Path to model weights")
    parser.add_argument("--min_similarity", type=float, required=True, help="Minimum similarity threshold")
    parser.add_argument("--device", type=str, required=True, help="Device to run the model on")
    args = parser.parse_args()

    dataset = ArticleDataset(file_path=args.in_file, image_dir=args.image_dir)
    processor = AutoProcessor.from_pretrained(args.clip_weights)

    model = CLIPScorer(args.clip_weights)
    model.to(args.device)
    model.eval()

    with torch.no_grad():
        doc_ids = []
        sent_ids = []
        image_ids = []
        predictions = []
        for did, doc_item in tqdm(dataset, desc="Compute scores with CLIP"):
            texts = list(doc_item["sids"].values())
            images = list(doc_item["iids"].values())
            images = [Image.open(img_path).convert("RGB") for img_path in images]

            inputs = processor(
                text=texts, images=images, return_tensors="pt", 
                padding=True, truncation=True, max_length=processor.tokenizer.model_max_length
            )
            batch = {k: v.to(args.device) for k, v in inputs.items()}

            scores = model.predict(batch)
            for i, sid in enumerate(list(doc_item["sids"].keys())):
                for j, iid in enumerate(list(doc_item["iids"].keys())):
                    score = scores[i, j].item()
                    if score >= args.min_similarity:
                        predictions.append(f"{did}\t{sid}\t{iid}\t{score}")

    logger.info(f"Saving {len(predictions)} coreference predictions to {args.out_file}")
    with open(args.out_file, "w") as fp:
        for i, pred in enumerate(predictions):
            result = f"{pred}"
            if i < len(predictions) - 1: 
                fp.write(result + "\n")
            else: 
                fp.write(result)