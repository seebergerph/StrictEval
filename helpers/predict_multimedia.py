import json
import logging
import argparse
import collections
import pandas as pd
import numpy as np
from scipy.optimize import linear_sum_assignment

logging.basicConfig(level=logging.INFO, format="%(filename)s - %(message)s")
logger = logging.getLogger(__name__)


def bipartite_matching(text_preds, image_preds, coref_scores):
    text_ids = list(text_preds.keys())
    image_ids = list(image_preds.keys())

    text_events = collections.defaultdict(dict)
    for tid, pred in text_preds.items():
        for event in pred["events"]:
            if not event["type"] in text_events[tid]:
                text_events[tid][event["type"]] = []
            text_events[tid][event["type"]].append(event)

    image_events = collections.defaultdict(dict)
    for iid, pred in image_preds.items():
        for event in pred["events"]:
            if not event["type"] in image_events[iid]:
                image_events[iid][event["type"]] = []
            image_events[iid][event["type"]].append(event)

    # Build cost matrix (negative scores → maximization)
    n_texts, n_images = len(text_ids), len(image_ids)
    cost_matrix = np.full((n_texts, n_images), 1e9)

    for i, tid in enumerate(text_ids):
        for j, iid in enumerate(image_ids):
            shared_events = set(list(text_events[tid].keys())) & set(list(image_events[iid].keys()))
            if len(shared_events) > 0:
                score = coref_scores.get((tid, iid), 0)
                cost_matrix[i, j] = -score  # negate for maximization

    # Solve assignment (minimize cost → maximize score)
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    coref_preds = []
    for i, j in zip(row_ind, col_ind):
        if cost_matrix[i, j] >= 1e9:  # skip invalid pairs
            continue

        tid, iid = text_ids[i], image_ids[j]
        if tid not in text_events or iid not in image_events:
            continue

        shared_events = set(list(text_events[tid].keys())) & set(list(image_events[iid].keys()))
        for event_type in shared_events:
            coref_preds.append((tid, iid, event_type, text_events[tid][event_type], image_events[iid][event_type]))

    return coref_preds


def greedy_matching(text_preds, image_preds, coref_scores):
    image_to_text_scores = collections.defaultdict(list)
    for (tid, iid), score in coref_scores.items():
        image_to_text_scores[iid].append((tid, score))

    text_events = collections.defaultdict(dict)
    for tid, pred in text_preds.items():
        for event in pred["events"]:
            if not event["type"] in text_events[tid]:
                text_events[tid][event["type"]] = []
            text_events[tid][event["type"]].append(event)

    image_events = collections.defaultdict(dict)
    for iid, pred in image_preds.items():
        for event in pred["events"]:
            if not event["type"] in image_events[iid]:
                image_events[iid][event["type"]] = []
            image_events[iid][event["type"]].append(event)

    coref_preds = []
    texts_matched = set()
    for iid, image_pred in image_preds.items():
        candidates = sorted(
            [(tid, score) for tid, score in image_to_text_scores.get(iid, [])
             if tid not in texts_matched],
            key=lambda x: x[1],
            reverse=True
        )

        for tid, _ in candidates:
            if tid not in text_events or iid not in image_events:
                continue

            shared_events = set(list(text_events[tid].keys())) & set(list(image_events[iid].keys()))
            if len(shared_events) > 0:
                texts_matched.add(tid)
                for event_type in shared_events:
                    coref_preds.append((tid, iid, event_type, text_events[tid][event_type], image_events[iid][event_type]))
                break

    return coref_preds


def threshold_matching(text_preds, image_preds, coref_scores, threshold=20.0):
    text_events = collections.defaultdict(dict)
    for tid, pred in text_preds.items():
        for event in pred["events"]:
            if not event["type"] in text_events[tid]:
                text_events[tid][event["type"]] = []
            text_events[tid][event["type"]].append(event)

    image_events = collections.defaultdict(dict)
    for iid, pred in image_preds.items():
        for event in pred["events"]:
            if not event["type"] in image_events[iid]:
                image_events[iid][event["type"]] = []
            image_events[iid][event["type"]].append(event)

    coref_preds = []
    for (tid, iid), score in coref_scores.items():
        if score < threshold:
            continue

        if tid not in text_events or iid not in image_events:
            continue

        shared_events = set(list(text_events[tid].keys())) & set(list(image_events[iid].keys()))
        for event_type in shared_events:
            coref_preds.append((tid, iid, event_type, text_events[tid][event_type], image_events[iid][event_type]))

    return coref_preds


def oracle_matching(text_preds, image_preds, gold_file):
    with open(gold_file, "r") as fp:
        coref_golds = [json.loads(line) for line in fp]
    coref_golds = set((item["text_id"], item["image_id"]) for item in coref_golds)

    text_events = collections.defaultdict(dict)
    for tid, pred in text_preds.items():
        for event in pred["events"]:
            if not event["type"] in text_events[tid]:
                text_events[tid][event["type"]] = []
            text_events[tid][event["type"]].append(event)

    image_events = collections.defaultdict(dict)
    for iid, pred in image_preds.items():
        for event in pred["events"]:
            if not event["type"] in image_events[iid]:
                image_events[iid][event["type"]] = []
            image_events[iid][event["type"]].append(event)

    coref_preds = []
    for (tid, iid) in coref_golds:
        if tid not in text_events or iid not in image_events:
            continue

        shared_events = set(list(text_events[tid].keys())) & set(list(image_events[iid].keys()))
        for event_type in shared_events:
            coref_preds.append((tid, iid, event_type, text_events[tid][event_type], image_events[iid][event_type]))

    return coref_preds


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute coreference scores between texts and images")
    parser.add_argument("--text_preds", type=str, required=True, help="Path to the text predictions file")
    parser.add_argument("--image_preds", type=str, required=True, help="Path to the image predictions file")
    parser.add_argument("--coref_preds", type=str, required=True, help="Path to the coreference predictions file")
    parser.add_argument("--method", type=str, required=True, help="Minimum score threshold for coreference")
    parser.add_argument("--min_score", type=float, required=False, help="Method for coreference resolution")
    parser.add_argument("--gold_file", type=str, required=False, help="Path to the gold annotations file")
    parser.add_argument("--out_file", type=str, required=True, help="Path to the output file")
    args = parser.parse_args()

    with open(args.text_preds, "r") as fp:
        text_preds = [json.loads(line) for line in fp]
    logger.info(f"Loaded {len(text_preds)} text predictions from {args.text_preds}")

    with open(args.image_preds, "r") as fp:
        image_preds = [json.loads(line) for line in fp]
    logger.info(f"Loaded {len(image_preds)} image predictions from {args.image_preds}")

    with open(args.coref_preds, "r") as fp:
        coref_count = 0
        coref_scores_dict = collections.defaultdict(dict)
        for item in fp:
            coref_count += 1
            parts = item.split("\t")
            coref_scores_dict[parts[0]][(parts[1], parts[2].replace(".jpg", ""))] = float(parts[3])
    logger.info(f"Loaded {coref_count} coreference predictions from {args.coref_preds}")


    text_preds_dict = collections.defaultdict(dict)
    for text_pred in text_preds:
        text_preds_dict[text_pred["doc_id"]][text_pred["wnd_id"]] = text_pred

    image_preds_dict = collections.defaultdict(dict)
    for image_pred in image_preds:
        image_preds_dict[image_pred["doc_id"]][image_pred["wnd_id"]] = image_pred


    multimedia_preds = []
    for doc_id in text_preds_dict.keys():
        if args.method == "bipartite":
            coref_events = bipartite_matching(text_preds_dict[doc_id], image_preds_dict[doc_id], coref_scores_dict[doc_id])
        elif args.method == "greedy":
            coref_events = greedy_matching(text_preds_dict[doc_id], image_preds_dict[doc_id], coref_scores_dict[doc_id])
        elif args.method == "oracle":
            coref_events = oracle_matching(text_preds_dict[doc_id], image_preds_dict[doc_id], args.gold_file)
        else:
            coref_events = threshold_matching(text_preds_dict[doc_id], image_preds_dict[doc_id], coref_scores_dict[doc_id], threshold=args.min_score)

        for coref_event in coref_events:
            tid, iid, et, text_events, image_events = coref_event
            for text_event in text_events:
                for image_event in image_events:
                    multimedia_pred = {
                        "doc_id": doc_id, "text_id": tid, "image_id": iid, "event_type": et,
                        "text_event": text_event, "image_event": image_event
                    }
                    multimedia_preds.append(multimedia_pred)

    logger.info(f"Saving {len(multimedia_preds)} multimedia predictions to {args.out_file}")
    pd.DataFrame(multimedia_preds).to_json(args.out_file, orient="records", lines=True)