import cv2
import torch
import collections
import numpy as np
import albumentations as A


def create_subtoken_map(encoding, tokens):
    starts, ends = [], []
    for i, _ in enumerate(tokens):
        token = encoding.word_to_tokens(i)
        if token is not None:
            starts.append(token[0])
            ends.append(token[1])
        else:
            starts.append(None)
            ends.append(None)
    tok2subtok = {
        i: (s, e) for i, (s, e) in enumerate(zip(starts, ends))
        if s is not None and e is not None
    }
    return tok2subtok


def tokens_to_subtokens(token_spans, subtoken_map):
    subtoken_spans = []
    for token_start, token_end in token_spans:
        # Skip spans that point to tokens outside the truncated encoding
        # if token_start not in subtoken_map or (token_end - 1) not in subtoken_map:
        #     continue
        subtoken_start = subtoken_map[token_start][0]
        subtoken_end = subtoken_map[token_end - 1][1]
        subtoken_spans.append((subtoken_start, subtoken_end))
    return subtoken_spans


def create_candidate_targets(candidates, targets, stoi):
    candidate_spans = []
    for candidate in candidates:
        candidate_start = candidate[0]
        candidate_end = candidate[1]
        candidate_span = (candidate_start, candidate_end)
        candidate_spans.append(candidate_span)

    ground_truth = collections.defaultdict(int)
    for target in targets:
        target_start = target[0]
        target_end = target[1]
        target_type = target[2]
        target_span = (target_start, target_end)
        ground_truth[target_span] = stoi[target_type]

    role_labels = [
        ground_truth[span] for span in candidate_spans
    ] # 0 for NONE (e.g. 'O') label
    return candidate_spans, role_labels


def mean_pooling(encodings, attention_mask=None):
    if attention_mask is not None:
        mask = attention_mask.unsqueeze(-1).float()
        encodings = encodings * mask
        encodings = encodings.sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
    else:
        encodings = encodings.mean(dim=1)
    return encodings


def token_mean_pooling(encodings, token_spans):
    batch_size, n_subtokens, hidden_size = encodings.size()
    _, max_tokens, _ = token_spans.size()

    arange = torch.arange(n_subtokens, device=encodings.device).view(1, 1, -1)

    start = token_spans[..., 0].unsqueeze(-1) # (batch, spans, 1)
    end = token_spans[..., 1].unsqueeze(-1) # (batch, spans, 1)
    mask = (arange >= start) & (arange < end) # (batch, spans, S)

    enc = encodings.unsqueeze(1).expand(-1, max_tokens, -1, -1) # (batch, spans, S, H)
    mask = mask.unsqueeze(-1) # (batch, spans, S, 1)
    enc = enc * mask # (batch, spans, S, H)

    sum_enc = enc.sum(dim=2) # (batch, spans, H)
    counts = mask.sum(dim=2).clamp(min=1e-6) # (batch, spans, 1)

    mean_enc = sum_enc / counts # (batch, spans, H)
    mean_enc = torch.nan_to_num(mean_enc)

    attn_mask = mask.any(dim=2).squeeze(-1) # (batch, spans)
    return mean_enc, attn_mask


def token_first_subtoken(encodings, token_spans):
    batch_size, n_subtokens, hidden_size = encodings.size()
    start_indices = token_spans[..., 0]  # (batch, spans)

    batch_indices = torch.arange(batch_size, device=encodings.device).unsqueeze(1)  # (batch, 1)

    token_enc = encodings[batch_indices, start_indices]  # (batch, spans, H)

    attn_mask = (token_spans[..., 0] < token_spans[..., 1])  # (batch, spans)
    return token_enc, attn_mask


def get_patch_indices(coordinate, image_size, patch_size):
    [x1, y1, x2, y2] = coordinate
    patch_num = int(image_size / patch_size)

    patch_indices = []
    for y in range(patch_num):
        for x in range(patch_num):
            px1 = x * patch_size
            py1 = y * patch_size
            px2 = px1 + patch_size
            py2 = py1 + patch_size

            # Check overlap between patch and bbox
            if not (x2 < px1 or x1 > px2 or y2 < py1 or y1 > py2):
                idx = y * patch_num + x
                patch_indices.append(idx + 1) # Add 1 as CLS token is 0
    return patch_indices


def patch_mean_pooling(encodings, patch_spans):
    object_encodings = []
    for sample_idx, sample_regions in enumerate(patch_spans):
        instance_encodings = []
        for region_indices in sample_regions:
            selected = encodings[sample_idx][region_indices]
            pooled = torch.mean(selected, dim=0)
            instance_encodings.append(pooled)
        instance_encodings = torch.stack(instance_encodings, dim=0)
        object_encodings.append(instance_encodings.unsqueeze(0))
    return torch.concat(object_encodings, dim=0)


class AugmentedImageProcessor:
    def __init__(self, processor, image_size, augment=False):
        self.processor = processor
        self.image_size = image_size

        if augment:
            self.transforms= A.Compose([
                A.RandomResizedCrop(
                    size=(self.image_size, self.image_size), scale=(0.7, 1.0), ratio=(0.75, 1.33), 
                    interpolation=cv2.INTER_CUBIC, always_apply=True
                ),
                A.HorizontalFlip(p=0.5),
                A.ColorJitter(brightness=(0.8, 1), contrast=(0.8, 1), saturation=(0.8, 1), p=0.4),
                A.Normalize(mean=processor.image_mean, std=processor.image_std)
            ], bbox_params=A.BboxParams(format="pascal_voc", label_fields="labels"))

        else:
            self.transforms = A.Compose([
                A.Resize(
                    height=self.image_size, width=self.image_size, interpolation=cv2.INTER_CUBIC, 
                    always_apply=True
                ),
                A.Normalize(mean=processor.image_mean, std=processor.image_std)
            ], bbox_params=A.BboxParams(format="pascal_voc", label_fields="labels"))

    def __call__(self, input, bboxes=None):
        if bboxes is None:
            bboxes = []
        input = np.asarray(input)
        preprocessed = self.transforms(image=input, bboxes=bboxes)
        pp_results = {"pixel_values": torch.tensor(preprocessed["image"]).permute((2, 0, 1)).unsqueeze(0)}
        return {"pixel_values": pp_results["pixel_values"], "bboxes": preprocessed["bboxes"]}