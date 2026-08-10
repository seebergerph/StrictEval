import os
import json
import torch
import logging
import torch.nn.utils.rnn as rnn
from torch.utils.data import Dataset
from PIL import Image

from src.utils import TaskType
from src.utils import NONE_LABEL
from src.models.utils import create_subtoken_map
from src.models.utils import tokens_to_subtokens
from src.models.utils import get_patch_indices

logger = logging.getLogger(__name__)


class DatasetTED(Dataset):
    def __init__(self, file_path, ontology_path, filter_events=False):
        with open(file_path, "r") as fp:
            self.dataset = [json.loads(line) for line in fp]

        with open(ontology_path, "r") as fp:
            self.ontology = json.load(fp)

        self.instances = []
        for item in self.dataset:
            labels = [NONE_LABEL] * len(item["tokens"])

            for event in item["events"]:
                for i in range(event["start"], event["end"]):
                    labels[i] = event["type"]

            if filter_events and len(item["events"]) == 0:
                continue

            instance = {
                "doc_id": item["doc_id"], "wnd_id": item["wnd_id"], 
                "tokens": item["tokens"], "labels": labels
            }
            self.instances.append(instance)

        type_set = set([NONE_LABEL])
        for event_type in self.ontology:
            type_set.add(event_type)
        self.type_set = {"event": type_set}

        logger.info(
            "DatasetTED loaded with {} instances and {} types.".format(
                len(self.instances), len(self.type_set['event'])
            )
        )

    def __len__(self):
        return len(self.instances)
    
    def __getitem__(self, idx):
        return self.instances[idx]


class DatasetTAE(Dataset):
    def __init__(self, file_path, ontology_path):
        with open(file_path, "r") as fp:
            self.dataset = [json.loads(line) for line in fp]
    
        with open(ontology_path, "r") as fp:
            self.ontology = json.load(fp)

        self.instances = []
        for item in self.dataset:
            for event in item["events"]:
                if event["type"] not in self.ontology:
                    continue

                argument_map = {}
                for argument in event["arguments"]:
                    arg_identifier = (argument["start"], argument["end"])
                    argument_map[arg_identifier] = argument["type"]

                labels = []
                entities = []
                for entity in item["entities"]:
                    entity_identifier = (entity["start"], entity["end"])
                    label = argument_map.get(entity_identifier, NONE_LABEL)
                    entities.append(entity)
                    labels.append(label)

                instance = {
                    "doc_id": item["doc_id"], "wnd_id": item["wnd_id"],
                    "tokens": item["tokens"], "entities": entities, "labels": labels, 
                    "event": event
                }
                self.instances.append(instance)

        event_type_set = set()
        role_type_set = set([NONE_LABEL])
        for event_type in self.ontology:
            event_type_set.add(event_type)
            for role_type in self.ontology[event_type]["roles"]:
                role_type_set.add(role_type)
        self.type_set = {"event": event_type_set, "role": role_type_set}

        logger.info(
            "DatasetTAE loaded with {} instances and {} types.".format(
                len(self.instances), len(self.type_set['role'])
            )
        )

    def __len__(self):
        return len(self.instances)
    
    def __getitem__(self, idx):
        return self.instances[idx]
    

class DatasetVED(Dataset):
    def __init__(self, file_path, ontology_path, image_dir, filter_events=False):
        with open(file_path, "r") as fp:
            self.dataset = [json.loads(line) for line in fp]

        with open(ontology_path, "r") as fp:
            self.ontology = json.load(fp)

        self.instances = []
        for item in self.dataset:
            image_path = os.path.join(image_dir, item["image"])

            events = item["events"]
            if len(events) == 0: labels = NONE_LABEL
            else: labels = events[0]["type"]

            if filter_events and labels not in self.ontology:
                continue

            instance = {
                "doc_id": item["doc_id"], "wnd_id": item["wnd_id"],
                "image": image_path, "labels": labels
            }
            self.instances.append(instance)

        type_set = set([NONE_LABEL])
        for event_type in self.ontology:
            type_set.add(event_type)
        self.type_set = {"event": type_set}

        logger.info(
            "DatasetVED loaded with {} instances and {} types.".format(
                len(self.instances), len(self.type_set['event'])
            )
        )

    def __len__(self):
        return len(self.instances)
    
    def __getitem__(self, idx):
        return self.instances[idx]


class DatasetVAE(Dataset):
    def __init__(self, file_path, ontology_path, image_dir):
        with open(file_path, "r") as fp:
            self.dataset = [json.loads(line) for line in fp]

        with open(ontology_path, "r") as fp:
            self.ontology = json.load(fp)

        self.instances = []
        for item in self.dataset:
            for event in item["events"]:
                if event["type"] not in self.ontology:
                    continue
                
                argument_map = {}
                for argument in event["arguments"]:
                    arg_identifier = tuple(argument["bbox"])
                    argument_map[arg_identifier] = argument["type"]

                labels = []
                objects = []
                for object_item in item["objects"]:
                    object_identifier = tuple(object_item["bbox"])
                    label = argument_map.get(object_identifier, NONE_LABEL)
                    objects.append(object_item)
                    labels.append(label)
                image_path = os.path.join(image_dir, item["image"])

                instance = {
                    "doc_id": item["doc_id"], "wnd_id": item["wnd_id"],
                    "image": image_path, "objects": objects, "labels": labels,
                    "event": event
                }
                self.instances.append(instance)

        event_type_set = set()
        role_type_set = set([NONE_LABEL])
        for event_type in self.ontology:
            event_type_set.add(event_type)
            for role_type in self.ontology[event_type]["roles"]:
                role_type_set.add(role_type)
        self.type_set = {"event": event_type_set, "role": role_type_set}

        logger.info(
            "DatasetVAE loaded with {} instances and {} types.".format(
                len(self.instances), len(self.type_set['role'])
            )
        )

    def __len__(self):
        return len(self.instances)
    
    def __getitem__(self, idx):
        return self.instances[idx]


class CollatorTED:
    def __init__(self, tokenizer, stoi, task_id_prefix):
        self.tokenizer = tokenizer
        self.stoi = stoi
        self.task_id_prefix = task_id_prefix

    def __call__(self, batch):
        batch_tokens = [instance["tokens"] for instance in batch]
        batch_labels = [instance["labels"] for instance in batch]
        token_nums = [len(text) for text in batch_tokens]

        encoding = self.tokenizer(
            batch_tokens, is_split_into_words=True, padding="longest", truncation=True, 
            return_tensors="pt"
        )
        input_ids, attention_mask = encoding["input_ids"], encoding["attention_mask"]

        batch_token_spans = []
        for idx in range(len(batch_tokens)):
            subtoken_map = create_subtoken_map(encoding=encoding[idx], tokens=batch_tokens[idx])
            token_spans = [[j, j+1] for j in range(len(batch_tokens[idx]))]
            token_spans = tokens_to_subtokens(token_spans, subtoken_map)
            batch_token_spans.append(torch.LongTensor(token_spans))
        batch_token_spans = rnn.pad_sequence(batch_token_spans, batch_first=True, padding_value=0)

        batch_labels = [torch.LongTensor([self.stoi["event"][l] for l in ls]) for ls in batch_labels]
        batch_labels = rnn.pad_sequence(batch_labels, batch_first=True, padding_value=-100)

        return (
            f"{self.task_id_prefix}-{TaskType.TEXT_ED}",
            {
                "input_ids": input_ids, "attention_mask": attention_mask, "labels": batch_labels, 
                "token_spans": batch_token_spans, "token_nums": token_nums, "instances": batch
            }
        )
    

class CollatorTAE:
    def __init__(self, tokenizer, stoi, task_id_prefix):
        self.tokenizer = tokenizer
        self.stoi = stoi
        self.task_id_prefix = task_id_prefix
        
    def __call__(self, batch):
        batch_tokens = [instance["tokens"] for instance in batch]
        batch_entities = [instance["entities"] for instance in batch]
        batch_labels = [instance["labels"] for instance in batch]
        batch_events = [e["event"]["type"] for e in batch]

        encoding = self.tokenizer(
            batch_tokens, is_split_into_words=True, padding="longest", truncation=True, 
            return_tensors="pt"
        )
        input_ids, attention_mask = encoding["input_ids"], encoding["attention_mask"]

        batch_entity_spans = []
        batch_original_spans = []
        batch_entity_labels = []
        for idx in range(len(batch_tokens)):
            subtoken_map = create_subtoken_map(encoding=encoding[idx], tokens=batch_tokens[idx])
            original_spans = [(ent["start"], ent["end"]) for ent in batch_entities[idx]]
            entity_spans = tokens_to_subtokens(original_spans, subtoken_map)
            entity_labels = [self.stoi["role"][label] for label in batch_labels[idx]]

            if len(entity_spans) == 0: entity_spans = [(0, 0)]
            if len(batch_labels[idx]) == 0: entity_labels = [-100]

            batch_entity_spans.append(torch.LongTensor(entity_spans))
            batch_entity_labels.append(torch.LongTensor(entity_labels))
            batch_original_spans.append(original_spans)
        batch_entity_spans = rnn.pad_sequence(batch_entity_spans, batch_first=True, padding_value=0)
        batch_entity_labels = rnn.pad_sequence(batch_entity_labels, batch_first=True, padding_value=-100)
        batch_events = torch.LongTensor([self.stoi["event"][e] for e in batch_events])    

        return (
            f"{self.task_id_prefix}-{TaskType.TEXT_EAE}",
            {
                "input_ids": input_ids, "attention_mask": attention_mask,
                "labels": batch_entity_labels, "entity_spans": batch_entity_spans, 
                "original_spans": batch_original_spans, "events": batch_events,
                "instances": batch
            }
        )
    

class CollatorVED:
    def __init__(self, processor, stoi, task_id_prefix):
        self.processor = processor
        self.stoi = stoi
        self.task_id_prefix = task_id_prefix

    def __call__(self, batch):
        batch_labels = [instance["labels"] for instance in batch]
        batch_images = [instance["image"] for instance in batch]
        batch_images = [Image.open(image).convert("RGB") for image in batch_images]

        encoding = [self.processor(image=image, bboxes=None) for image in batch_images]
        pixel_values = torch.stack([e["pixel_values"] for e in encoding])
        # batch_labels = torch.LongTensor([self.stoi["event"][label] for label in batch_labels])
        batch_labels = torch.LongTensor([self.stoi["event"].get(label, -100) for label in batch_labels])

        return (
            f"{self.task_id_prefix}-{TaskType.VISION_ED}",
            {
                "pixel_values": pixel_values, "labels": batch_labels, "instances": batch
            }
        )


class CollatorVAE:
    def __init__(self, processor, stoi, task_id_prefix):
        self.processor = processor
        self.stoi = stoi
        self.task_id_prefix = task_id_prefix

    def __call__(self, batch):
        batch_labels = [instance["labels"] for instance in batch]
        batch_images = [instance["image"] for instance in batch]
        batch_images = [Image.open(image).convert("RGB") for image in batch_images]
        batch_objects = [instance["objects"] for instance in batch]
        batch_events = [e["event"]["type"] for e in batch]

        batch_bboxes = [[obj["bbox"] for obj in objs] for objs in batch_objects]
        encoding = [
            self.processor(
                image=batch_images[idx], bboxes=batch_bboxes[idx], labels=batch_labels[idx]
            ) 
            for idx in range(len(batch_images))
        ]
        pixel_values = torch.stack([e["pixel_values"] for e in encoding])

        batch_object_spans = []
        batch_original_boxes = []
        batch_object_labels = []
        max_num_objects = max([len(objs) for objs in batch_objects])
        for idx in range(len(batch_images)):
            object_indices = [
                torch.LongTensor(get_patch_indices(bbox, 
                                  image_size=self.processor.image_size, 
                                  patch_size=self.processor.patch_size))
                for bbox in encoding[idx]["bboxes"]
            ]
            object_labels = [self.stoi["role"][label] for label in encoding[idx]["labels"]]

            if len(object_labels) != len(object_indices): 
                print(len(object_indices), len(object_labels), len(batch_labels[idx]))

            if len(object_indices) == 0: 
                object_indices = [torch.LongTensor([0])]
                object_labels = [-100]

            for _ in range(max_num_objects - len(object_indices)):
                object_indices.append(torch.LongTensor([0]))
                object_labels.append(-100)
            batch_object_spans.append(object_indices)
            batch_object_labels.append(object_labels)
            batch_original_boxes.append(batch_bboxes[idx])

        batch_object_labels = torch.LongTensor(batch_object_labels)
        batch_events = torch.LongTensor([self.stoi["event"][e] for e in batch_events])       

        return (
            f"{self.task_id_prefix}-{TaskType.VISION_EAE}",
            {
                "pixel_values": pixel_values, "labels": batch_object_labels, 
                "object_spans": batch_object_spans, "original_objects": batch_original_boxes, 
                "events": batch_events, "instances": batch
            }
        )