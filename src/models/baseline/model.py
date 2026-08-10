import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel
from transformers import CLIPModel

from src.utils import NONE_LABEL
from src.models.utils import token_mean_pooling
from src.models.utils import patch_mean_pooling
from src.models.modules import MLP
    

class TextEncoder(nn.Module):
    def __init__(self, model_name):
        super(TextEncoder, self).__init__()
        self.model = AutoModel.from_pretrained(model_name)
        self.hidden_size = self.model.config.hidden_size

    def forward(self, input_ids, attention_mask=None):
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state
        return hidden_states


class VisionEncoder(nn.Module):
    def __init__(self, model_name):
        super(VisionEncoder, self).__init__()
        model = CLIPModel.from_pretrained(model_name)
        self.projection = model.visual_projection
        self.model = model.vision_model
        self.hidden_size = self.model.config.hidden_size
        self.pooling_size = self.model.config.projection_dim
        
    def forward(self, pixel_values, attention_mask=None):
        outputs = self.model(pixel_values=pixel_values)
        image_features = self.projection(outputs.pooler_output)
        return image_features, outputs.last_hidden_state


class TEDModel(nn.Module):
    def __init__(self, config, stoi):
        super(TEDModel, self).__init__()
        self.itos = {v: k for k, v in stoi["event"].items()}
        self.encoder = TextEncoder(config["text_backbone"])
        self.head = MLP([self.encoder.hidden_size, len(self.itos)])

    def forward(self, inputs, train=True):
        t_features = self.encoder(inputs["input_ids"], inputs["attention_mask"])
        t_features, _ = token_mean_pooling(t_features, inputs["token_spans"])
        logits = self.head(t_features)
        if train:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), inputs["labels"].view(-1)
            )
            return dict(loss=loss, logits=logits)
        return dict(logits=logits)
    
    @torch.inference_mode()
    def predict(self, inputs):
        model_outputs = self.forward(inputs, train=False)
        probs = torch.softmax(model_outputs["logits"], dim=-1)
        internal_preds = torch.argmax(model_outputs["logits"], dim=-1)

        transformed_preds = []
        for i, internal_pred in enumerate(internal_preds):
            token_preds = []
            for j, token_pred in enumerate(internal_pred):
                if j >= inputs["token_nums"][i]: break
                event_type = self.itos[token_pred.item()]
                conf = probs[i][j, token_pred.item()].item()
                token_preds.append(([j, j+1, event_type], conf))
            transformed_preds.append(token_preds)
            
        predictions = []
        for instance, preds in zip(inputs["instances"], transformed_preds):
            pred_events = [
                {
                    "type": pred[0][2], "start": pred[0][0], "end": pred[0][1],
                    "text": " ".join(instance["tokens"][pred[0][0]:pred[0][1]]), 
                    "conf": pred[1], "arguments": []
                } 
                for pred in preds if pred[0][2] != NONE_LABEL
            ]

            predictions.append({
                "doc_id": instance["doc_id"],
                "wnd_id": instance["wnd_id"],
                "events": pred_events
            })
        return dict(preds=predictions)


class TAEModel(nn.Module):
    def __init__(self, config, stoi):
        super(TAEModel, self).__init__()
        self.itos = {v: k for k, v in stoi["role"].items()}
        self.encoder = TextEncoder(config["text_backbone"])
        self.head = MLP([self.encoder.hidden_size + 128, len(self.itos)])
        self.event_embedding = nn.Embedding(len(stoi["event"]), 128)
    
    def forward(self, inputs, train=True):
        t_features = self.encoder(inputs["input_ids"], inputs["attention_mask"])
        t_features, _ = token_mean_pooling(t_features, inputs["entity_spans"])

        e_features = self.event_embedding(inputs["events"]).unsqueeze(1)
        e_features = e_features.repeat(1, t_features.size(1), 1)

        z_features = torch.cat([t_features, e_features], dim=-1)
        logits = self.head(z_features)

        if train:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), inputs["labels"].view(-1)
            )
            return dict(loss=loss, logits=logits)
        return dict(logits=logits)
    
    @torch.inference_mode()
    def predict(self, inputs):
        model_outputs = self.forward(inputs, train=False)
        probs = torch.softmax(model_outputs["logits"], dim=-1)
        internal_preds = torch.argmax(model_outputs["logits"], dim=-1)

        transformed_preds = []
        for i, internal_pred in enumerate(internal_preds):
            entity_preds = []
            for j, entity_pred in enumerate(internal_pred):
                if j >= len(inputs["original_spans"][i]): break
                original_span = inputs["original_spans"][i][j]
                role = self.itos[entity_pred.item()]
                conf = probs[i][j][entity_pred.item()].item()
                entity_preds.append(([*original_span, role], conf))
            transformed_preds.append(entity_preds)

        predictions = []
        for instance, preds in zip(inputs["instances"], transformed_preds):
            pred_args = [
                {
                    "type": pred[0][2], "start": pred[0][0], "end": pred[0][1], 
                    "text": " ".join(instance["tokens"][pred[0][0]:pred[0][1]]), 
                    "conf": pred[1]
                }
                for pred in preds if pred[0][2] != NONE_LABEL
            ]

            predictions.append({
                "doc_id": instance["doc_id"],
                "wnd_id": instance["wnd_id"],
                "events": [{
                    "type": instance["event"]["type"], "start": instance["event"]["start"],
                    "end": instance["event"]["end"], "text": instance["event"]["text"],
                    "conf": instance["event"].get("conf"), "arguments": pred_args
                }]
            })
        return dict(preds=predictions)


class VEDModel(nn.Module):
    def __init__(self, config, stoi):
        super(VEDModel, self).__init__()
        self.itos = {v: k for k, v in stoi["event"].items()}
        self.encoder = VisionEncoder(config["vision_backbone"])
        self.head = MLP([self.encoder.pooling_size, len(self.itos)])
        self.multilabel = config.get("multilabel", False)
        print("VEDModel multilabel:", self.multilabel)

    def forward(self, inputs, train=True):
        v_cls_features, v_features = self.encoder(inputs["pixel_values"], None)

        logits = self.head(v_cls_features)

        if train:
            if self.multilabel:
                loss = F.binary_cross_entropy_with_logits(
                    logits, F.one_hot(inputs["labels"], num_classes=logits.size(-1)).float()
                )
            else:
                loss = F.cross_entropy(logits, inputs["labels"])
            return dict(loss=loss, logits=logits)
        return dict(logits=logits)
    
    @torch.inference_mode()
    def predict(self, inputs):
        model_outputs = self.forward(inputs, train=False)

        if self.multilabel:
            probs = torch.sigmoid(model_outputs["logits"])
            internal_preds = (probs > 0.5).long()
        else:
            probs = torch.softmax(model_outputs["logits"], dim=-1)
            internal_preds = torch.argmax(model_outputs["logits"], dim=-1)

        predictions = []
        for instance, pred, prob in zip(inputs["instances"], internal_preds, probs):
            pred_events = []

            if self.multilabel:
                for label_idx, active in enumerate(pred):
                    if active.item() == 1 and self.itos[label_idx] != NONE_LABEL:
                        pred_events.append({
                            "type": self.itos[label_idx],
                            "conf": prob[label_idx].item(),
                            "arguments": []
                        })
            else:
                if self.itos[pred.item()] != NONE_LABEL:
                    pred_events.append({
                        "type": self.itos[pred.item()],
                        "conf": prob[pred.item()].item(),
                        "arguments": []
                    })

            predictions.append({
                "doc_id": instance["doc_id"],
                "wnd_id": instance["wnd_id"],
                "events": pred_events
            })
        return dict(preds=predictions)


class VAEModel(nn.Module):
    def __init__(self, config, stoi):
        super(VAEModel, self).__init__()
        self.itos = {v: k for k, v in stoi["role"].items()}
        self.encoder = VisionEncoder(config["vision_backbone"])
        self.head = MLP([self.encoder.hidden_size + 128, len(self.itos)])
        self.event_embedding = nn.Embedding(len(stoi["event"]), 128)
    
    def forward(self, inputs, train=True):
        v_cls_features, v_features = self.encoder(inputs["pixel_values"], None)
        v_features = patch_mean_pooling(v_features, inputs["object_spans"])

        e_features = self.event_embedding(inputs["events"]).unsqueeze(1)
        e_features = e_features.repeat(1, v_features.size(1), 1)

        z_features = torch.cat([v_features, e_features], dim=-1)
        logits = self.head(z_features)

        if train:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), inputs["labels"].view(-1)
            )
            return dict(loss=loss, logits=logits)
        return dict(logits=logits)
    
    @torch.inference_mode()
    def predict(self, inputs):
        model_outputs = self.forward(inputs, train=False)
        probs = torch.softmax(model_outputs["logits"], dim=-1)
        internal_preds = torch.argmax(model_outputs["logits"], dim=-1)

        transformed_preds = []
        for i, internal_pred in enumerate(internal_preds):
            object_preds = []
            for j, object_pred in enumerate(internal_pred):
                if j >= len(inputs["original_objects"][i]):
                    break
                original_bbox = inputs["original_objects"][i][j]
                role = self.itos[object_pred.item()]
                conf = probs[i][j][object_pred.item()].item()
                object_preds.append(([*original_bbox, role], conf))
            transformed_preds.append(object_preds)

        predictions = []
        for instance, pred in zip(inputs["instances"], transformed_preds):
            pred_args = [
                {
                    "type": pred[0][-1], "bbox": pred[0][:4], "conf": pred[1]
                }
                for pred in pred if pred[0][-1] != NONE_LABEL
            ]

            predictions.append({
                "doc_id": instance["doc_id"],
                "wnd_id": instance["wnd_id"],
                "events": [{
                    "type": instance["event"]["type"],
                    "conf": instance["event"].get("conf"),
                    "arguments": pred_args
                }]
            })
        return dict(preds=predictions)