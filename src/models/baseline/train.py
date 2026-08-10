import os
import json
import torch
import logging
import torch.optim as optim
from tqdm import tqdm
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoImageProcessor
from transformers import get_cosine_schedule_with_warmup

import src.metrics as metrics
from src.utils import TaskType, NONE_LABEL
from src.utils import batch_to_device
from src.utils import generate_label_stoi

from src.models.modules import ImageProcessor
from src.models.baseline.data import DatasetTED, DatasetTAE, DatasetVED, DatasetVAE
from src.models.baseline.data import CollatorTED, CollatorTAE, CollatorVED, CollatorVAE
from src.models.baseline.model import TEDModel, TAEModel, VEDModel, VAEModel

logger = logging.getLogger(__name__)


def get_param_groups(model, config):
    encoder_params = []
    other_params = []

    for name, param in model.named_parameters():
        if name.startswith("encoder"):
            encoder_params.append(param)
        else:
            other_params.append(param)

    param_groups = [
        {
            "params": encoder_params,
            "lr": config["encoder_learning_rate"],
            "weight_decay": config["encoder_weight_decay"]
        },
        {
            "params": other_params,
            "lr": config["base_learning_rate"],
            "weight_decay": config["base_weight_decay"]
        }
    ]
    return param_groups


def train_epoch(dataloader, model, optimizer, scheduler, task, epoch, device):
    model.train()
    total_loss = 0.
    for task_id, batch in tqdm(dataloader, desc=f"Epoch {epoch+1} | Train | {task}"):
        batch = batch_to_device(batch, device)
        loss = model(batch, task)["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        total_loss += loss.item()
    total_loss = total_loss / len(dataloader)
    logger.info(f"Epoch {epoch+1} | Train | {task} | Loss: {total_loss:.4f}")
    return model, total_loss


def valid_epoch(dataloader, model, metric, task, epoch, device):
    model.eval()
    with torch.no_grad():
        predictions = []
        for task_id, batch in tqdm(dataloader, desc=f"Epoch {epoch+1} | Valid | {task}"):
            batch = batch_to_device(batch, device)
            outputs = model.predict(batch)["preds"]
            predictions.extend(outputs)
        scores = metric(preds=predictions, golds=dataloader.dataset.dataset)
    return scores, predictions


def train_task_ted(config, train_iter, valid_iter, model):
    device = config["device"]
    task = TaskType.TEXT_ED
    model.to(device)

    train_steps = len(train_iter) * config["epochs"]
    optimizer = optim.AdamW(get_param_groups(model=model, config=config["optimizer"]))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_training_steps=train_steps, num_warmup_steps=0
    )

    best_valid_f1 = 0.0
    for epoch in range(config["epochs"]):
        model, loss = train_epoch(
            dataloader=train_iter, model=model, optimizer=optimizer, 
            scheduler=scheduler, task=task, epoch=epoch, device=device
        )

        scores, _ = valid_epoch(
            dataloader=valid_iter, model=model, metric=metrics.evaluate_ted, 
            task=task, epoch=epoch, device=device
        )

        logger.info("Epoch {0} | Valid | {1} | P {2:.2f} | R {3:.2f} | F {4:.2f}".format(
            epoch + 1, task, scores["precision"], scores["recall"], scores["f1"]
        ))
       
        if scores["f1"] > best_valid_f1:
            best_valid_f1 = scores["f1"]
            checkpoint_path = os.path.join(config["ckpt_dir"], f"{task}_model.pt")
            logger.info("Saving best model checkpoint to {}".format(checkpoint_path))
            torch.save(model.state_dict(), checkpoint_path)


def train_task_ved(config, train_iter, valid_iter, model):
    device = config["device"]
    task = TaskType.VISION_ED
    model.to(device)

    train_steps = len(train_iter) * config["epochs"]
    optimizer = optim.AdamW(get_param_groups(model=model, config=config["optimizer"]))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_training_steps=train_steps, num_warmup_steps=0
    )

    best_valid_f1 = 0.0
    for epoch in range(config["epochs"]):
        model, loss = train_epoch(
            dataloader=train_iter, model=model, optimizer=optimizer, 
            scheduler=scheduler, task=task, epoch=epoch, device=device
        )

        scores, _ = valid_epoch(
            dataloader=valid_iter, model=model, metric=metrics.evaluate_ved, 
            task=task, epoch=epoch, device=device
        )

        logger.info("Epoch {0} | Valid | {1} | P {2:.2f} | R {3:.2f} | F {4:.2f}".format(
            epoch + 1, task, scores["precision"], scores["recall"], scores["f1"]
        ))
       
        if scores["f1"] > best_valid_f1:
            best_valid_f1 = scores["f1"]
            checkpoint_path = os.path.join(config["ckpt_dir"], f"{task}_model.pt")
            logger.info("Saving best model checkpoint to {}".format(checkpoint_path))
            torch.save(model.state_dict(), checkpoint_path)


def train_task_tae(config, train_iter, valid_iter, model):
    device = config["device"]
    task = TaskType.TEXT_EAE
    model.to(device)

    train_steps = len(train_iter) * config["epochs"]
    optimizer = optim.AdamW(get_param_groups(model=model, config=config["optimizer"]))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_training_steps=train_steps, num_warmup_steps=0
    )

    best_valid_f1 = 0.0
    for epoch in range(config["epochs"]):
        model, loss = train_epoch(
            dataloader=train_iter, model=model, optimizer=optimizer, 
            scheduler=scheduler, task=task, epoch=epoch, device=device
        )

        scores, _ = valid_epoch(
            dataloader=valid_iter, model=model, metric=metrics.evaluate_tae, 
            task=task, epoch=epoch, device=device
        )

        logger.info("Epoch {0} | Valid | {1} | P {2:.2f} | R {3:.2f} | F {4:.2f}".format(
            epoch + 1, task, scores["precision"], scores["recall"], scores["f1"]
        ))
       
        if scores["f1"] > best_valid_f1:
            best_valid_f1 = scores["f1"]
            checkpoint_path = os.path.join(config["ckpt_dir"], f"{task}_model.pt")
            logger.info("Saving best model checkpoint to {}".format(checkpoint_path))
            torch.save(model.state_dict(), checkpoint_path)


def train_task_vae(config, train_iter, valid_iter, model):
    device = config["device"]
    task = TaskType.VISION_EAE
    model.to(device)

    train_steps = len(train_iter) * config["epochs"]
    optimizer = optim.AdamW(get_param_groups(model=model, config=config["optimizer"]))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_training_steps=train_steps, num_warmup_steps=0
    )

    best_valid_f1 = 0.0
    for epoch in range(config["epochs"]):
        model, loss = train_epoch(
            dataloader=train_iter, model=model, optimizer=optimizer, 
            scheduler=scheduler, task=task, epoch=epoch, device=device
        )

        scores, _ = valid_epoch(
            dataloader=valid_iter, model=model, metric=metrics.evaluate_vae, 
            task=task, epoch=epoch, device=device
        )

        logger.info("Epoch {0} | Valid | {1} | P {2:.2f} | R {3:.2f} | F {4:.2f}".format(
            epoch + 1, task, scores["precision"], scores["recall"], scores["f1"]
        ))
       
        if scores["f1"] > best_valid_f1:
            best_valid_f1 = scores["f1"]
            checkpoint_path = os.path.join(config["ckpt_dir"], f"{task}_model.pt")
            logger.info("Saving best model checkpoint to {}".format(checkpoint_path))
            torch.save(model.state_dict(), checkpoint_path)


def train(config):
    if config["task"] == TaskType.TEXT_ED or config["task"] == TaskType.TEXT_EAE:
        tokenizer = AutoTokenizer.from_pretrained(config["model"]["text_backbone"])
    
    if config["task"] == TaskType.VISION_ED or config["task"] == TaskType.VISION_EAE:
        processor = AutoImageProcessor.from_pretrained(config["model"]["vision_backbone"])
        processor_train = ImageProcessor(processor, config["model"]["image_size"], config["model"]["patch_size"], augment=True)
        processor_test = ImageProcessor(processor, config["model"]["image_size"], config["model"]["patch_size"], augment=False)

    if config["task"] == TaskType.TEXT_ED:
        train_data = DatasetTED(**config["datasets"]["ted_train_data"])
        valid_data = DatasetTED(**config["datasets"]["ted_valid_data"])
        stoi = {"event": generate_label_stoi(train_data.type_set["event"])}
        train_collator = CollatorTED(tokenizer, stoi=stoi, task_id_prefix="train")
        test_collator = CollatorTED(tokenizer, stoi=stoi, task_id_prefix="valid")

        train_iter_kws = {"batch_size": config["train_batch_size"], "num_workers": config["workers"], "shuffle": True}
        valid_iter_kws = {"batch_size": config["test_batch_size"], "num_workers": config["workers"], "shuffle": False}
        train_iter = DataLoader(train_data, collate_fn=train_collator, **train_iter_kws)
        valid_iter = DataLoader(valid_data, collate_fn=test_collator, **valid_iter_kws)

        label_dict = {TaskType.TEXT_ED: stoi}
        with open(os.path.join(config["exp_dir"], f"{TaskType.TEXT_ED}_label_dict.json"), "w") as fp:
            json.dump(label_dict, fp, indent=4)

        model = TEDModel(config["model"], stoi=label_dict[TaskType.TEXT_ED])
        logger.info("Train task: {}".format(config["task"]))
        train_task_ted(config, train_iter, valid_iter, model)


    elif config["task"] == TaskType.TEXT_EAE:
        train_data = DatasetTAE(**config["datasets"]["tae_train_data"])
        valid_data = DatasetTAE(**config["datasets"]["tae_valid_data"])
        stoi = {
            "event": generate_label_stoi(train_data.type_set["event"]), 
            "role": generate_label_stoi(train_data.type_set["role"])
        }
        train_collator = CollatorTAE(tokenizer, stoi=stoi, task_id_prefix="train")
        test_collator = CollatorTAE(tokenizer, stoi=stoi, task_id_prefix="valid")

        train_iter_kws = {"batch_size": config["train_batch_size"], "num_workers": config["workers"], "shuffle": True}
        valid_iter_kws = {"batch_size": config["test_batch_size"], "num_workers": config["workers"], "shuffle": False}
        train_iter = DataLoader(train_data, collate_fn=train_collator, **train_iter_kws)
        valid_iter = DataLoader(valid_data, collate_fn=test_collator, **valid_iter_kws)

        label_dict = {TaskType.TEXT_EAE: stoi}
        with open(os.path.join(config["exp_dir"], f"{TaskType.TEXT_EAE}_label_dict.json"), "w") as fp:
            json.dump(label_dict, fp, indent=4)

        model = TAEModel(config["model"], stoi=label_dict[TaskType.TEXT_EAE])
        logger.info("Train task: {}".format(config["task"]))
        train_task_tae(config, train_iter, valid_iter, model)


    elif config["task"] == TaskType.VISION_ED:
        train_data = DatasetVED(**config["datasets"]["ved_train_data"])
        valid_data = DatasetVED(**config["datasets"]["ved_valid_data"])

        if config["model"].get("multilabel"):
            train_data.type_set["event"] = set([l for l in train_data.type_set["event"] if l != NONE_LABEL])

        stoi = {"event": generate_label_stoi(train_data.type_set["event"])}
        train_collator = CollatorVED(processor_train, stoi=stoi, task_id_prefix="train")
        test_collator = CollatorVED(processor_test, stoi=stoi, task_id_prefix="valid")

        train_iter_kws = {"batch_size": config["train_batch_size"], "num_workers": config["workers"], "shuffle": True}
        valid_iter_kws = {"batch_size": config["test_batch_size"], "num_workers": config["workers"], "shuffle": False}
        train_iter = DataLoader(train_data, collate_fn=train_collator, **train_iter_kws)
        valid_iter = DataLoader(valid_data, collate_fn=test_collator, **valid_iter_kws)

        label_dict = {TaskType.VISION_ED: stoi}
        with open(os.path.join(config["exp_dir"], f"{TaskType.VISION_ED}_label_dict.json"), "w") as fp:
            json.dump(label_dict, fp, indent=4)

        model = VEDModel(config["model"], stoi=label_dict[TaskType.VISION_ED])
        logger.info("Train task: {}".format(config["task"]))
        train_task_ved(config, train_iter, valid_iter, model)
        

    elif config["task"] == TaskType.VISION_EAE:
        train_data = DatasetVAE(**config["datasets"]["vae_train_data"])
        valid_data = DatasetVAE(**config["datasets"]["vae_valid_data"])
        stoi = {
            "event": generate_label_stoi(train_data.type_set["event"]), 
            "role": generate_label_stoi(train_data.type_set["role"])
        }
        train_collator = CollatorVAE(processor_train, stoi=stoi, task_id_prefix="train")
        test_collator = CollatorVAE(processor_test, stoi=stoi, task_id_prefix="valid")

        train_iter_kws = {"batch_size": config["train_batch_size"], "num_workers": config["workers"], "shuffle": True}
        valid_iter_kws = {"batch_size": config["test_batch_size"], "num_workers": config["workers"], "shuffle": False}
        train_iter = DataLoader(train_data, collate_fn=train_collator, **train_iter_kws)
        valid_iter = DataLoader(valid_data, collate_fn=test_collator, **valid_iter_kws)

        label_dict = {TaskType.VISION_EAE: stoi}
        with open(os.path.join(config["exp_dir"], f"{TaskType.VISION_EAE}_label_dict.json"), "w") as fp:
            json.dump(label_dict, fp, indent=4)
            
        model = VAEModel(config["model"], stoi=label_dict[TaskType.VISION_EAE])
        logger.info("Train task: {}".format(config["task"]))
        train_task_vae(config, train_iter, valid_iter, model)