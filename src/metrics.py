import numpy as np
from itertools import product
from scipy.optimize import linear_sum_assignment


def evaluate_ted(preds, golds):
    gold_ed_cls = []
    for gold in golds:
        gold_ed_cls.extend([
            (gold["doc_id"], gold["wnd_id"], event["type"].lower(), event["start"], event["end"])
            for event in gold["events"]
        ])
    gold_ed_cls = set(gold_ed_cls)

    pred_ed_cls = []
    for pred in preds:
        pred_ed_cls.extend([
            (pred["doc_id"], pred["wnd_id"], event["type"].lower(), event["start"], event["end"])
            for event in pred["events"]
        ])
    pred_ed_cls = set(pred_ed_cls)

    num_preds = len(pred_ed_cls)
    num_golds = len(gold_ed_cls)
    num_matched = len(gold_ed_cls & pred_ed_cls)

    info = {"pred_num": num_preds, "gold_num": num_golds, "match_num": num_matched}
    scores = compute_prf_scores(num_preds, num_golds, num_matched)
    return {**info, **scores}


def evaluate_tae(preds, golds, ignore_trigger=False):
    gold_ae_cls = []
    for gold in golds:
        for event in gold["events"]:
            if ignore_trigger:
                gold_ae_cls.extend([
                    (gold["doc_id"], gold["wnd_id"], event["type"].lower(), role["type"].lower(), 
                     role["start"], role["end"])
                    for role in event["arguments"]
                ])
            else:
                gold_ae_cls.extend([
                    (gold["doc_id"], gold["wnd_id"], event["type"].lower(), event["start"],
                    event["end"], role["type"].lower(), role["start"], role["end"])
                    for role in event["arguments"]
                ])
    gold_ae_cls = set(gold_ae_cls)

    pred_ae_cls = []
    for pred in preds:
        for event in pred["events"]:
            if ignore_trigger:
                pred_ae_cls.extend([
                    (pred["doc_id"], pred["wnd_id"], event["type"].lower(), role["type"].lower(), 
                     role["start"], role["end"])
                    for role in event["arguments"]
                ])
            else:
                pred_ae_cls.extend([
                    (pred["doc_id"], pred["wnd_id"], event["type"].lower(), event["start"],
                    event["end"], role["type"].lower(), role["start"], role["end"])
                    for role in event["arguments"]
                ])
    pred_ae_cls = set(pred_ae_cls)

    num_preds = len(pred_ae_cls)
    num_golds = len(gold_ae_cls)
    num_matched = len(gold_ae_cls & pred_ae_cls)

    info = {"pred_num": num_preds, "gold_num": num_golds, "match_num": num_matched}
    scores = compute_prf_scores(num_preds, num_golds, num_matched)
    return {**info, **scores}


def evaluate_ved(preds, golds):
    gold_ed_cls = []
    for gold in golds:
        gold_ed_cls.extend([
            (gold["doc_id"], gold["wnd_id"], event["type"].lower())
            for event in gold["events"]
        ])
    gold_ed_cls = set(gold_ed_cls)

    pred_ed_cls = []
    for pred in preds:
        pred_ed_cls.extend([
            (pred["doc_id"], pred["wnd_id"], event["type"].lower())
            for event in pred["events"]
        ])
    pred_ed_cls = set(pred_ed_cls)

    num_preds = len(pred_ed_cls)
    num_golds = len(gold_ed_cls)
    num_matched = len(gold_ed_cls & pred_ed_cls)

    info = {"pred_num": num_preds, "gold_num": num_golds, "match_num": num_matched}
    scores = compute_prf_scores(num_preds, num_golds, num_matched)
    return {**info, **scores}


# Note: original many-to-many matching
def evaluate_vae(preds, golds, iou=0.5):
    gold_ae_cls = []
    for gold in golds:
        for event in gold["events"]:
            gold_ae_cls.extend([
                (gold["doc_id"], gold["wnd_id"], event["type"].lower(), 
                 role["type"].lower(), *role["bbox"]) # bbox is xyxy
                for role in event["arguments"]
            ])
    gold_ae_cls = set(gold_ae_cls)

    pred_ae_cls = []
    for pred in preds:
        for event in pred["events"]:
            pred_ae_cls.extend([
                (pred["doc_id"], pred["wnd_id"], event["type"].lower(),
                 role["type"].lower(), *role["bbox"]) # bbox is xyxy
                for role in event["arguments"]
            ])
    pred_ae_cls = set(pred_ae_cls)

    gold_instances = {}
    for item in gold_ae_cls:
        identifier = (item[0], item[1])
        gold_instances.setdefault(identifier, []).append(item[2:])

    pred_instances = {}
    for item in pred_ae_cls:
        identifier = (item[0], item[1])
        pred_instances.setdefault(identifier, []).append(item[2:])

    total_match, total_pred, total_gold = 0, len(pred_ae_cls), len(gold_ae_cls)
    for identifier in gold_instances:
        pred = pred_instances.get(identifier, [])
        gold = gold_instances[identifier]

        for p, g in product(pred, gold):
            # Matches event & role & bbox iou > 0.5
            has_intersection, iou_score = compute_intersection(p[2:], g[2:], iou_threshold=iou)
            if p[0] == g[0] and p[1] == g[1] and has_intersection:
                total_match += 1

    info = {"pred_num": total_pred, "gold_num": total_gold, "match_num": total_match}
    scores = compute_prf_scores(total_pred, total_gold, total_match)
    return {**info, **scores}


# Note: corrected one-to-one matching
def evaluate_vae_adjusted(preds, golds, iou=0.5):
    gold_ae_cls = []
    for gold in golds:
        for event in gold["events"]:
            gold_ae_cls.extend([
                (gold["doc_id"], gold["wnd_id"], event["type"].lower(), 
                 role["type"].lower(), *role["bbox"]) # bbox is xyxy
                for role in event["arguments"]
            ])
    gold_ae_cls = set(gold_ae_cls)

    pred_ae_cls = []
    for pred in preds:
        for event in pred["events"]:
            pred_ae_cls.extend([
                (pred["doc_id"], pred["wnd_id"], event["type"].lower(),
                 role["type"].lower(), *role["bbox"]) # bbox is xyxy
                for role in event["arguments"]
            ])
    pred_ae_cls = set(pred_ae_cls)

    gold_instances = {}
    for item in gold_ae_cls:
        identifier = (item[0], item[1])
        gold_instances.setdefault(identifier, []).append(item[2:])

    pred_instances = {}
    for item in pred_ae_cls:
        identifier = (item[0], item[1])
        pred_instances.setdefault(identifier, []).append(item[2:])

    total_match, total_pred, total_gold = 0, len(pred_ae_cls), len(gold_ae_cls)
    for identifier in gold_instances:
        pred = pred_instances.get(identifier, [])
        gold = gold_instances[identifier]
        n_pred, n_gold = len(pred), len(gold)

        if n_pred == 0 or n_gold == 0:
            continue

        # Cost matrix
        cost_matrix = np.zeros((n_pred, n_gold))
        for i, p in enumerate(pred):
            for j, g in enumerate(gold):
                p_bbox, g_bbox = p[2:], g[2:]
                has_intersection, iou_score = compute_intersection(p_bbox, g_bbox, iou_threshold=iou)
                if p[0] == g[0] and p[1] == g[1] and has_intersection:
                    cost_matrix[i, j] = iou_score

        # Hungarian algorithm
        row_idx, col_idx = linear_sum_assignment(cost_matrix, maximize=True)
        matches = sum(cost_matrix[r, c] > 0 for r, c in zip(row_idx, col_idx))
        total_match += matches

    info = {"pred_num": total_pred, "gold_num": total_gold, "match_num": total_match}
    scores = compute_prf_scores(total_pred, total_gold, total_match)
    return {**info, **scores}


def evaluate_med(multimedia_preds, multimedia_golds, use_subset=False, ignore_trigger=False):
    text_ids = list(set([gold["text_id"] for gold in multimedia_golds]))
    image_ids = list(set([gold["image_id"] for gold in multimedia_golds]))

    if use_subset:
        multimedia_preds = [
            pred for pred in multimedia_preds 
            if pred["text_id"] in text_ids and pred["image_id"] in image_ids
        ]

    gold_ed_cls = []
    for gold in multimedia_golds:
        if ignore_trigger:
            gold_ed_cls.append(
                (gold["doc_id"], gold["text_id"], gold["image_id"], gold["event_type"])
            )
        else:
            gold_ed_cls.append(
                (gold["doc_id"], gold["text_id"], gold["image_id"], gold["event_type"], 
                 gold["text_event"]["start"], gold["text_event"]["end"])
            )
    gold_ed_cls = set(gold_ed_cls)

    pred_ed_cls = []
    for pred in multimedia_preds:
        if ignore_trigger:
            pred_ed_cls.append(
                (pred["doc_id"], pred["text_id"], pred["image_id"], pred["event_type"])
            )
        else:
            pred_ed_cls.append(
                (pred["doc_id"], pred["text_id"], pred["image_id"], pred["event_type"], 
                 pred["text_event"]["start"], pred["text_event"]["end"])
            )
    pred_ed_cls = set(pred_ed_cls)

    num_preds = len(pred_ed_cls)
    num_golds = len(gold_ed_cls)
    num_matched = len(gold_ed_cls & pred_ed_cls)

    info = {"pred_num": num_preds, "gold_num": num_golds, "match_num": num_matched}
    scores = compute_prf_scores(num_preds, num_golds, num_matched)
    return {**info, **scores}


# Note: original many-to-many matching
def evaluate_mae(multimedia_preds, multimedia_golds, iou=0.5, use_subset=False, ignore_coref=False):
    text_ids = list(set([gold["text_id"] for gold in multimedia_golds]))
    image_ids = list(set([gold["image_id"] for gold in multimedia_golds]))

    if use_subset:
        multimedia_preds = [
            pred for pred in multimedia_preds 
            if pred["text_id"] in text_ids and pred["image_id"] in image_ids
        ]

    if ignore_coref:
        text_preds = [
            {"doc_id": pred["doc_id"], "wnd_id": f"{pred['text_id']}", "events": [pred["text_event"]]} 
            for pred in multimedia_preds   
        ]
        text_golds = [
            {"doc_id": gold["doc_id"], "wnd_id": f"{gold['text_id']}", "events": [gold["text_event"]]}
            for gold in multimedia_golds
        ]
    else:
        text_preds = [
            {"doc_id": pred["doc_id"], "wnd_id": f"{pred['text_id']}-{pred['image_id']}", "events": [pred["text_event"]]} 
            for pred in multimedia_preds   
        ]
        text_golds = [
            {"doc_id": gold["doc_id"], "wnd_id": f"{gold['text_id']}-{gold['image_id']}", "events": [gold["text_event"]]}
            for gold in multimedia_golds
        ]
    text_results = evaluate_tae(preds=text_preds, golds=text_golds)

    if ignore_coref:
        image_preds = [
            {"doc_id": pred["doc_id"], "wnd_id": f"{pred['image_id']}", "events": [pred["image_event"]]}
            for pred in multimedia_preds
        ]
        image_golds = [
            {"doc_id": gold["doc_id"], "wnd_id": f"{gold['image_id']}", "events": [gold["image_event"]]}
            for gold in multimedia_golds
        ]
    else:
        image_preds = [
            {"doc_id": pred["doc_id"], "wnd_id": f"{pred['text_id']}-{pred['image_id']}", "events": [pred["image_event"]]}
            for pred in multimedia_preds
        ]
        image_golds = [
            {"doc_id": gold["doc_id"], "wnd_id": f"{gold['text_id']}-{gold['image_id']}", "events": [gold["image_event"]]}
            for gold in multimedia_golds
        ]
    image_results = evaluate_vae(preds=image_preds, golds=image_golds, iou=iou)

    mm_scores = compute_prf_scores(
        predicted=text_results["pred_num"] + image_results["pred_num"],
        gold=text_results["gold_num"] + image_results["gold_num"],
        matched=text_results["match_num"] + image_results["match_num"]
    )
    # mm_scores["text"] = text_results
    # mm_scores["image"] = image_results
    print("\tMAE text results:", text_results)
    print("\tMAE image results:", image_results)

    info = {
        "pred_num": text_results["pred_num"] + image_results["pred_num"], 
        "gold_num": text_results["gold_num"] + image_results["gold_num"], 
        "match_num": text_results["match_num"] + image_results["match_num"]
    }
    return {**info, **mm_scores}


# Note: original many-to-many matching
def evaluate_mae_adjusted(multimedia_preds, multimedia_golds, iou=0.5, use_subset=False, ignore_coref=False):
    text_ids = list(set([gold["text_id"] for gold in multimedia_golds]))
    image_ids = list(set([gold["image_id"] for gold in multimedia_golds]))

    if use_subset:
        multimedia_preds = [
            pred for pred in multimedia_preds 
            if pred["text_id"] in text_ids and pred["image_id"] in image_ids
        ]


    if ignore_coref:
        text_preds = [
            {"doc_id": pred["doc_id"], "wnd_id": f"{pred['text_id']}", "events": [pred["text_event"]]} 
            for pred in multimedia_preds   
        ]
        text_golds = [
            {"doc_id": gold["doc_id"], "wnd_id": f"{gold['text_id']}", "events": [gold["text_event"]]}
            for gold in multimedia_golds
        ]
    else:
        text_preds = [
            {"doc_id": pred["doc_id"], "wnd_id": f"{pred['text_id']}-{pred['image_id']}", "events": [pred["text_event"]]} 
            for pred in multimedia_preds   
        ]
        text_golds = [
            {"doc_id": gold["doc_id"], "wnd_id": f"{gold['text_id']}-{gold['image_id']}", "events": [gold["text_event"]]}
            for gold in multimedia_golds
        ]
    text_results = evaluate_tae(preds=text_preds, golds=text_golds)

    if ignore_coref:
        image_preds = [
            {"doc_id": pred["doc_id"], "wnd_id": f"{pred['image_id']}", "events": [pred["image_event"]]}
            for pred in multimedia_preds
        ]
        image_golds = [
            {"doc_id": gold["doc_id"], "wnd_id": f"{gold['image_id']}", "events": [gold["image_event"]]}
            for gold in multimedia_golds
        ]
    else:
        image_preds = [
            {"doc_id": pred["doc_id"], "wnd_id": f"{pred['text_id']}-{pred['image_id']}", "events": [pred["image_event"]]}
            for pred in multimedia_preds
        ]
        image_golds = [
            {"doc_id": gold["doc_id"], "wnd_id": f"{gold['text_id']}-{gold['image_id']}", "events": [gold["image_event"]]}
            for gold in multimedia_golds
        ]
    image_results = evaluate_vae_adjusted(preds=image_preds, golds=image_golds, iou=iou)

    mm_scores = compute_prf_scores(
        predicted=text_results["pred_num"] + image_results["pred_num"],
        gold=text_results["gold_num"] + image_results["gold_num"],
        matched=text_results["match_num"] + image_results["match_num"]
    )
    print("\tMAE text results:", text_results)
    print("\tMAE image results:", image_results)

    info = {
        "pred_num": text_results["pred_num"] + image_results["pred_num"], 
        "gold_num": text_results["gold_num"] + image_results["gold_num"], 
        "match_num": text_results["match_num"] + image_results["match_num"]
    }
    return {**info, **mm_scores}


def compute_intersection(pred_box, gold_box, iou_threshold=0.5, prec_threshold=0.9, count_inside=False):
    iou = compute_intersection_boxes(pred_box=pred_box, gold_box=gold_box)
    if iou >= iou_threshold: 
        return True, iou

    # From original M2E2 code
    if count_inside:
        precision = compute_precision_boxes(pred_box=pred_box, gold_box=gold_box)
        if precision >= prec_threshold: 
            return True, iou
    return False, iou


def compute_intersection_boxes(pred_box, gold_box):
    x1, y1 = max(pred_box[0], gold_box[0]), max(pred_box[1], gold_box[1])
    x2, y2 = min(pred_box[2], gold_box[2]), min(pred_box[3], gold_box[3])

    interArea = max(x2 - x1, 0) * max(y2 - y1, 0)
    predArea = (pred_box[2] - pred_box[0]) * (pred_box[3] - pred_box[1])
    groundArea = (gold_box[2] - gold_box[0]) * (gold_box[3] - gold_box[1])
    unionArea = max(predArea + groundArea - interArea, 1e-4)
    iou = interArea / float(unionArea)
    return iou


def compute_precision_boxes(pred_box, gold_box, iou=0.5):
    x1, y1 = max(pred_box[0], gold_box[0]), max(pred_box[1], gold_box[1])
    x2, y2 = min(pred_box[2], gold_box[2]), min(pred_box[3], gold_box[3])

    interArea = max(x2 - x1, 0) * max(y2 - y1, 0)
    predArea = (pred_box[2] - pred_box[0]) * (pred_box[3] - pred_box[1])
    precision = interArea / float(predArea)
    return precision


def compute_prf_scores(predicted, gold, matched):
    def safe_div(num, denom):
        return num / denom if denom > 0 else 0.0
    prec = safe_div(matched, predicted)
    rec = safe_div(matched, gold)
    f1 = safe_div(2 * prec * rec, prec + rec)
    prec, rec, f1 = prec * 100.0, rec * 100.0, f1 * 100.0
    return {"precision": prec, "recall": rec, "f1": f1}