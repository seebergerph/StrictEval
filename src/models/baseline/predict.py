import os
import json
import copy
import torch
import logging
import pandas as pd
from tqdm import tqdm
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from transformers import AutoImageProcessor

from src.utils import TaskType
from src.utils import batch_to_device
from src.models.modules import ImageProcessor
from src.models.baseline.data import DatasetTED, DatasetTAE, DatasetVED, DatasetVAE
from src.models.baseline.data import CollatorTED, CollatorTAE, CollatorVED, CollatorVAE
from src.models.baseline.model import TEDModel, TAEModel, VEDModel, VAEModel

logger = logging.getLogger(__name__)


def predict_task(dataloader, model, task, device):
    model.eval()
    with torch.no_grad():
        predictions = []
        for task_id, batch in tqdm(dataloader, desc=f"Predict | {task}"):
            batch = batch_to_device(batch, device)
            outputs = model.predict(batch)["preds"]
            predictions.extend(outputs)
    return predictions


def postprocess_ted_predictions(predictions, dataset):
    instance_map = {}
    for pred_item in predictions:
        identifier = (pred_item["doc_id"], pred_item["wnd_id"])
        instance_map.setdefault(identifier, []).extend(pred_item["events"])

    instances = []
    for instance in copy.deepcopy(dataset):
        identifier = (instance["doc_id"], instance["wnd_id"])
        instance["events"] = instance_map.get(identifier, [])
        instances.append(instance)
    return instances


def postprocess_ved_predictions(predictions, dataset):
    instance_map = {}
    for pred_item in predictions:
        identifier = (pred_item["doc_id"], pred_item["wnd_id"])
        instance_map.setdefault(identifier, []).extend(pred_item["events"])

    instances = []
    for instance in copy.deepcopy(dataset):
        identifier = (instance["doc_id"], instance["wnd_id"])
        instance["events"] = instance_map.get(identifier, [])
        instances.append(instance)
    return instances


def postprocess_tae_predictions(predictions, dataset):
    event_map = {}
    for pred_item in predictions:
        for event in pred_item["events"]:
            identifier = (pred_item["doc_id"], pred_item["wnd_id"], event["type"],
                          event["start"], event["end"], event["text"], event["conf"])
            event_map.setdefault(identifier, []).extend(event["arguments"])

    merged_events = []
    for (doc_id, wnd_id, event_type, start, end, text, conf), args in event_map.items():
        merged_events.append({
            "doc_id": doc_id,
            "wnd_id": wnd_id,
            "events": [{
                "type": event_type,
                "start": start,
                "end": end,
                "text": text,
                "conf": conf,
                "arguments": args
            }]
        })
    
    instance_map = {}
    for pred_item in merged_events:
        identifier = (pred_item["doc_id"], pred_item["wnd_id"])
        instance_map.setdefault(identifier, []).extend(pred_item["events"])

    instances = []
    for instance in copy.deepcopy(dataset):
        identifier = (instance["doc_id"], instance["wnd_id"])
        instance["events"] = instance_map.get(identifier, [])
        instances.append(instance)
    return instances


def postprocess_vae_predictions(predictions, dataset):
    event_map = {}
    for pred_item in predictions:
        for event in pred_item["events"]:
            identifier = (pred_item["doc_id"], pred_item["wnd_id"], event["type"],
                          event["conf"])
            event_map.setdefault(identifier, []).extend(event["arguments"])
            
    merged_events = []
    for (doc_id, wnd_id, event_type, conf), args in event_map.items():
        merged_events.append({
            "doc_id": doc_id,
            "wnd_id": wnd_id,
            "events": [{
                "type": event_type,
                "conf": conf,
                "arguments": args
            }]
        })
    
    instance_map = {}
    for pred_item in merged_events:
        identifier = (pred_item["doc_id"], pred_item["wnd_id"])
        instance_map.setdefault(identifier, []).extend(pred_item["events"])

    instances = []
    for instance in copy.deepcopy(dataset):
        identifier = (instance["doc_id"], instance["wnd_id"])
        instance["events"] = instance_map.get(identifier, [])
        instances.append(instance)
    return instances


def predict(config):
    if config["task"] == TaskType.TEXT_ED or config["task"] == TaskType.TEXT_EAE:
        tokenizer = AutoTokenizer.from_pretrained(config["model"]["text_backbone"])
    
    if config["task"] == TaskType.VISION_ED or config["task"] == TaskType.VISION_EAE:
        processor = AutoImageProcessor.from_pretrained(config["model"]["vision_backbone"])
        processor = ImageProcessor(processor, config["model"]["image_size"], config["model"]["patch_size"])

    label_dict = json.load(open(os.path.join(config["exp_dir"], f"{config['task']}_label_dict.json"), "r"))

    if config["task"] == TaskType.TEXT_ED:
        test_data = DatasetTED(**config["datasets"]["ted_test_data"])
        test_collator = CollatorTED(tokenizer, stoi=label_dict[TaskType.TEXT_ED], task_id_prefix="test")
        test_iter_kws = {"batch_size": config["test_batch_size"], "num_workers": config["workers"]}
        test_iter = DataLoader(test_data, collate_fn=test_collator, **test_iter_kws)

        model = TEDModel(config["model"], stoi=label_dict[TaskType.TEXT_ED])
        model.load_state_dict(torch.load(config["checkpoint"], map_location=config["device"]))
        model.to(config["device"])

        logger.info("Predict task: {}".format(config["task"]))
        predictions = predict_task(test_iter, model, TaskType.TEXT_ED, config["device"])
        predictions = postprocess_ted_predictions(predictions, test_data.dataset)
        out_file = os.path.join(config["exp_dir"], config["out_file"])
        pd.DataFrame(predictions).to_json(out_file, orient="records", lines=True)

    elif config["task"] == TaskType.TEXT_EAE:
        test_data = DatasetTAE(**config["datasets"]["tae_test_data"])
        test_collator = CollatorTAE(tokenizer, stoi=label_dict[TaskType.TEXT_EAE], task_id_prefix="test")
        test_iter_kws = {"batch_size": config["test_batch_size"], "num_workers": config["workers"]}
        test_iter = DataLoader(test_data, collate_fn=test_collator, **test_iter_kws)

        model = TAEModel(config["model"], stoi=label_dict[TaskType.TEXT_EAE])
        model.load_state_dict(torch.load(config["checkpoint"], map_location=config["device"]))
        model.to(config["device"])

        logger.info("Predict task: {}".format(config["task"]))
        predictions = predict_task(test_iter, model, TaskType.TEXT_EAE, config["device"])
        predictions = postprocess_tae_predictions(predictions, test_data.dataset)
        out_file = os.path.join(config["exp_dir"], config["out_file"])
        pd.DataFrame(predictions).to_json(out_file, orient="records", lines=True)

    elif config["task"] == TaskType.VISION_ED:
        test_data = DatasetVED(**config["datasets"]["ved_test_data"])
        test_collator = CollatorVED(processor, stoi=label_dict[TaskType.VISION_ED], task_id_prefix="test")
        test_iter_kws = {"batch_size": config["test_batch_size"], "num_workers": config["workers"]}
        test_iter = DataLoader(test_data, collate_fn=test_collator, **test_iter_kws)

        model = VEDModel(config["model"], stoi=label_dict[TaskType.VISION_ED])
        model.load_state_dict(torch.load(config["checkpoint"], map_location=config["device"]))
        model.to(config["device"])

        predictions = predict_task(test_iter, model, TaskType.VISION_ED, config["device"])
        predictions = postprocess_ved_predictions(predictions, test_data.dataset)
        out_file = os.path.join(config["exp_dir"], config["out_file"])
        pd.DataFrame(predictions).to_json(out_file, orient="records", lines=True)

    elif config["task"] == TaskType.VISION_EAE:
        test_data = DatasetVAE(**config["datasets"]["vae_test_data"])
        test_collator = CollatorVAE(processor, stoi=label_dict[TaskType.VISION_EAE], task_id_prefix="test")
        test_iter_kws = {"batch_size": config["test_batch_size"], "num_workers": config["workers"]}
        vae_test_iter = DataLoader(test_data, collate_fn=test_collator, **test_iter_kws)

        model = VAEModel(config["model"], stoi=label_dict[TaskType.VISION_EAE])
        model.load_state_dict(torch.load(config["checkpoint"], map_location=config["device"]))
        model.to(config["device"])

        predictions = predict_task(vae_test_iter, model, TaskType.VISION_EAE, config["device"])
        predictions = postprocess_vae_predictions(predictions, test_data.dataset)
        out_file = os.path.join(config["exp_dir"], config["out_file"])
        pd.DataFrame(predictions).to_json(out_file, orient="records", lines=True)