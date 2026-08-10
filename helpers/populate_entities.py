import json
import logging
import requests
import argparse
import pandas as pd
from tqdm import tqdm
from stanfordcorenlp import StanfordCoreNLP

logging.basicConfig(level=logging.INFO, format="%(filename)s - %(message)s")
logger = logging.getLogger(__name__)


class StanfordNER:
    def __init__(self, path):
        self.nlp = StanfordCoreNLP(path, lang="en")

    def call_with_tokens(self, tokens):
        text = " ".join(tokens).encode("utf-8")
        response = requests.post(
            self.nlp.url,
            headers={"Connection": "close"},
            params={
                "properties": str({
                    "annotators": "ner", "outputFormat": "json", "tokenize.whitespace": "true"
                }),
                "pipelineLanguage": self.nlp.lang
            },
            data=text
        )
        response_dict = json.loads(response.text)
        return response_dict

    def call_with_text(self, text):
        text = text.encode("utf-8")
        response = requests.post(
            self.nlp.url,
            headers={"Connection": "close"},
            params={
                "properties": str({
                    "annotators": "ner", "outputFormat": "json"
                }),
                "pipelineLanguage": self.nlp.lang
            },
            data=text
        )
        response_dict = json.loads(response.text)
        return response_dict

    def transform_result(self, response_dict):
        words = []
        ner_tags = []
        for s in response_dict["sentences"]:
            for token in s["tokens"]:
                words.append(token["originalText"])
                ner_tags.append(token["ner"])
        result = list(zip(words, ner_tags))
        return result

    def run(self, text, is_tokenized=False):
        if is_tokenized:
            response_dict = self.call_with_tokens(text)
        else:
            response_dict = self.call_with_text(text)
        result = self.transform_result(response_dict)

        words, tags = [], []
        for i in range(len(result)):
            word, tag = result[i]
            words.append(word)
            if tag != "O":
                tags.append((word, tag, i))

        entities = []
        stack = []
        for tag in tags:
            if not stack:
                stack.append(tag)
            else:
                if stack[-1][1] == tag[1] and stack[-1][2] + 1 == tag[2]:
                    stack.append(tag)
                else:
                    entities.append((stack[0][1], stack[0][2], stack[0][2] + len(stack)))
                    stack = [tag]
        if stack:
            entities.append((stack[0][1], stack[0][2], stack[0][2] + len(stack)))
        return words, entities
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract entity candidates from texts")
    parser.add_argument("--in_file", type=str, required=True, help="Path to text dataset")
    parser.add_argument("--out_file", type=str, required=True, help="Path to output file")
    parser.add_argument("--corenlp_weights", type=str, required=True, help="Path to CoreNLP weights")
    args = parser.parse_args()

    model = StanfordNER(args.corenlp_weights)

    with open(args.in_file, "r", encoding="utf-8") as fp:
        dataset = [json.loads(line) for line in fp]
    logger.info(f"Loaded text dataset with {len(dataset)} samples.")

    for sample in tqdm(dataset, total=len(dataset), desc="Populate with CoreNLP"):
        is_tokenized = "tokens" in sample
        if is_tokenized:
            tokens, entities = model.run(sample["tokens"], is_tokenized=is_tokenized)
            assert len(tokens) == len(sample["tokens"])
        else:
            tokens, entities = model.run(sample["text"], is_tokenized=is_tokenized)
            sample["tokens"] = tokens

        pred_entities = [{
            "type": e[0], "start": e[1], "end": e[2], "text": sample["tokens"][e[1]:e[2]]
        } for e in entities]
        sample["entities"] = pred_entities

    logger.info(f"Saving predictions to {args.out_file}")
    pd.DataFrame(dataset).to_json(args.out_file, orient="records", lines=True)