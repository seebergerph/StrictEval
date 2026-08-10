import cv2
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import albumentations as A
from torchcrf import CRF as TorchCRF
from transformers import AutoModel
from transformers import CLIPVisionModel


class TextEncoder(nn.Module):
    def __init__(self, model_name, projection_dim=None):
        super(TextEncoder, self).__init__()
        self.model = AutoModel.from_pretrained(model_name)
        self.model_hidden_size = self.model.config.hidden_size

        if projection_dim is not None:
            self.projection = nn.Linear(self.model_hidden_size, projection_dim)
            self.model_hidden_size = projection_dim
        else:
            self.projection = nn.Identity()

    def forward(self, input_ids, attention_mask=None):
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = self.projection(outputs.last_hidden_state)
        return hidden_states


class VisionEncoder(nn.Module):
    def __init__(self, model_name, projection_dim=None):
        super(VisionEncoder, self).__init__()
        self.model = CLIPVisionModel.from_pretrained(model_name)
        self.model_hidden_size = self.model.config.hidden_size
        
        if projection_dim is not None:
            self.projection = nn.Linear(self.model_hidden_size, projection_dim)
            self.model_hidden_size = projection_dim
        else:
            self.projection = nn.Identity()

    def forward(self, pixel_values, attention_mask=None):
        outputs = self.model(pixel_values=pixel_values)
        hidden_states = self.projection(outputs.last_hidden_state)
        return hidden_states


class MLP(nn.Module):
    def __init__(self, dimensions, activation="relu", dropout=0.1):
        super(MLP, self).__init__()
        self.layers = nn.ModuleList([
            nn.Linear(dimensions[i], dimensions[i + 1])
            for i in range(len(dimensions) - 1)
        ])
        self.activation = getattr(torch, activation)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs):
        outputs = []
        for i, layer in enumerate(self.layers):
            if i > 0:
                inputs = self.activation(inputs)
                inputs = self.dropout(inputs)
            inputs = layer(inputs)
            outputs.append(inputs)
        return outputs[-1]
    

class CRF(nn.Module):
    def __init__(self, vocabulary):
        super(CRF, self).__init__()
        self.vocabulary = vocabulary
        self.crf = TorchCRF(len(vocabulary), batch_first=True)
        self._apply_bio_constraints()

    def _apply_bio_constraints(self):
        impossible = -100.0

        def get_prefix_and_type(label):
            if label == "O": 
                return "O", "O"
            else:
                parts = label.split("-")
                prefix = parts[0]
                label_type = "-".join(parts[1:])
                return prefix, label_type

        # Mask normal transistions
        for label_from, label_from_idx in self.vocabulary.items():
            label_from_prefix, label_from_type = get_prefix_and_type(label_from)

            for label_to, label_to_idx in self.vocabulary.items():
                label_to_prefix, label_to_type = get_prefix_and_type(label_to)

                if not any([
                    label_from_prefix in ["B", "I", "O"] and label_to_prefix in ["B", "O"],
                    label_from_prefix in ["B", "I"] and label_to_prefix == "I"
                    and label_from_type == label_to_type
                ]):
                    self.crf.transitions.data[label_to_idx, label_from_idx] = impossible

        # Mask start/end transitions
        for label, label_idx in self.vocabulary.items():
            if label.startswith("I-"):
                self.crf.start_transitions.data[label_idx] = impossible

            if label.startswith("B-") or label.startswith("I-"):
                self.crf.end_transitions.data[label_idx] = impossible

    def tag_paths_to_spans(self, paths, token_nums, token_probs):
        batch_mentions = []
        itos = {i: s for s, i in self.vocabulary.items()}

        for i, path in enumerate(paths):
            mentions = []
            cur_mention = None
            cur_mention_prob_sum = 0.0
            path = path[:token_nums[i]]

            for j, tag_idx in enumerate(path):
                if tag_idx not in itos:
                    tag = "O"
                else:
                    tag = itos[tag_idx]

                if tag == "O":
                    prefix = tag = "O"
                else:
                    prefix, tag = tag.split("-", 1)

                tag_prob = token_probs[i, j, tag_idx].item()

                if prefix == "B":
                    if cur_mention:
                        mentions.append((cur_mention, cur_mention_prob_sum / (cur_mention[1]-cur_mention[0])))
                    cur_mention = [j, j + 1, tag]
                    cur_mention_prob_sum = tag_prob

                elif prefix == "I":
                    if cur_mention is None:
                        # Treat it as B-*
                        cur_mention = [j, j + 1, tag]
                        cur_mention_prob_sum = tag_prob

                    elif cur_mention[-1] == tag:
                        cur_mention[1] = j + 1
                        cur_mention_prob_sum += tag_prob

                    else:
                        # Treat it as B-*
                        mentions.append((cur_mention, cur_mention_prob_sum / (cur_mention[1]-cur_mention[0])))
                        cur_mention = [j, j + 1, tag]
                        cur_mention_prob_sum = tag_prob
                else:
                    if cur_mention:
                        mentions.append((cur_mention, cur_mention_prob_sum / (cur_mention[1]-cur_mention[0])))
                    cur_mention = None

            if cur_mention:
                mentions.append((cur_mention, cur_mention_prob_sum / (cur_mention[1]-cur_mention[0])))
            batch_mentions.append(mentions)
        return batch_mentions

    def forward(self, emissions, tags, mask, reduction="mean"):
        log_likelihood = self.crf(emissions, tags, mask=mask, reduction=reduction)
        return -1. * log_likelihood, log_likelihood

    def decode(self, emissions, mask):
        return self.crf.decode(emissions, mask=mask), F.softmax(emissions, dim=-1)


class ImageProcessor:
    def __init__(self, processor, image_size, patch_size, augment=False):
        self.processor = processor
        self.image_size = image_size
        self.patch_size = patch_size

        transforms = [
            A.LongestMaxSize(max_size=self.image_size, interpolation=cv2.INTER_CUBIC),
            A.PadIfNeeded(min_height=self.image_size, min_width=self.image_size)
        ]

        if augment:
            transforms.append(
                A.RandomResizedCrop(
                    size=(self.image_size, self.image_size), scale=(0.8, 1.0), 
                    interpolation=cv2.INTER_CUBIC, always_apply=True
                )
            )
            transforms.append(A.HorizontalFlip(p=0.5))
            transforms.append(A.ColorJitter(p=0.2))

        transforms.append(A.Normalize(mean=processor.image_mean, std=processor.image_std))
        self.transforms = A.Compose(
            transforms, bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"], clip=True)
        )

    def __call__(self, image, bboxes=None, labels=None):
        if bboxes is None:
            bboxes, labels = [], []
        input = np.asarray(image)
        preprocessed = self.transforms(image=input, bboxes=bboxes, labels=labels)
        pixel_values = torch.tensor(preprocessed["image"]).permute((2, 0, 1))
        return {
            "pixel_values": pixel_values, "bboxes": preprocessed["bboxes"], 
            "labels": preprocessed["labels"]
        }