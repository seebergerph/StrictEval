import yaml
import torch
import types
import random
import numpy as np
from torch.utils.data import DataLoader


TaskType = types.SimpleNamespace(
    VISION_ED="VED", TEXT_ED="TED",
    VISION_EAE="VAE", TEXT_EAE="TAE",
    MULTI_ED="MED", MULTI_EAE="MAE"
)
NONE_LABEL = "O"


def load_yaml_config(config_path, args=None):
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)
    if args is not None:
        config = {**vars(args), **config}
    return config


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    

def batch_to_device(batch, device):
    return {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in batch.items()
    }


def generate_label_stoi(type_set, bio_tags=False):
    label_stoi = {}
    for label in sorted(type_set):
        if bio_tags and label != NONE_LABEL:
            if not "B-" + label in label_stoi:
                label_stoi["B-" + label] = len(label_stoi)
            if not "I-" + label in label_stoi:
                label_stoi["I-" + label] = len(label_stoi)
        else:
            if not label in label_stoi:
                label_stoi[label] = len(label_stoi)
    return label_stoi


def load_all_datasets(config, ted_dataset_cls, tae_dataset_cls, ved_dataset_cls, vae_dataset_cls):
    ted_item = {
        "train": ted_dataset_cls(config["data_params"]["ted_train_file"]),
        "dev": ted_dataset_cls(config["data_params"]["ted_dev_file"]),
        "test": ted_dataset_cls(config["data_params"]["ted_test_file"]),
    }
    ted_item["stoi"] = generate_label_stoi(
        ted_item["train"].type_set | ted_item["dev"].type_set | ted_item["test"].type_set
    )[0]

    tae_item = {
        "train": tae_dataset_cls(config["data_params"]["tae_train_file"]),
        "dev": tae_dataset_cls(config["data_params"]["tae_dev_file"]),
        "test": tae_dataset_cls(config["data_params"]["tae_test_file"]),
    }
    tae_item["stoi"] = generate_label_stoi(
        tae_item["train"].type_set | tae_item["dev"].type_set | tae_item["test"].type_set
    )[0]

    image_dir = config["data_params"]["image_dir"]

    ved_item = {
        "train": ved_dataset_cls(config["data_params"]["ved_train_file"], image_dir),
        "dev": ved_dataset_cls(config["data_params"]["ved_dev_file"], image_dir),
        "test": ved_dataset_cls(config["data_params"]["ved_test_file"], image_dir),
    }
    ved_item["stoi"] = generate_label_stoi(
        ved_item["train"].type_set | ved_item["dev"].type_set | ved_item["test"].type_set
    )[0]

    vae_item = {
        "train": vae_dataset_cls(config["data_params"]["vae_train_file"], image_dir),
        "dev": vae_dataset_cls(config["data_params"]["vae_dev_file"], image_dir),
        "test": vae_dataset_cls(config["data_params"]["vae_test_file"], image_dir),
    }
    vae_item["stoi"] = generate_label_stoi(
        vae_item["train"].type_set | vae_item["dev"].type_set | vae_item["test"].type_set
    )[0]

    return {
        TaskType.TEXT_ED: ted_item, TaskType.TEXT_EAE: tae_item,
        TaskType.VISION_ED: ved_item, TaskType.VISION_EAE: vae_item
    }


def get_split_dataloaders(datasets, tokenizer, processor, split, tag, ted_collator_cls,
                          tae_collator_cls, ved_collator_cls, vae_collator_cls, **kwargs):
    ted_collator = ted_collator_cls(tokenizer, datasets[TaskType.TEXT_ED]["stoi"])
    tae_collator = tae_collator_cls(tokenizer, datasets[TaskType.TEXT_EAE]["stoi"])
    ved_collator = ved_collator_cls(processor, datasets[TaskType.VISION_ED]["stoi"])
    vae_collator = vae_collator_cls(processor, datasets[TaskType.VISION_EAE]["stoi"])

    def collate_with_tag(collator, tag, task):
        return lambda batch: ((f"{tag}-{task}", task), collator(batch))

    ted_dataloader = DataLoader(
        datasets[TaskType.TEXT_ED][split], 
        collate_fn=collate_with_tag(ted_collator, tag, TaskType.TEXT_ED), 
        **kwargs
    )

    tae_dataloader = DataLoader(
        datasets[TaskType.TEXT_EAE][split], 
        collate_fn=collate_with_tag(tae_collator, tag, TaskType.TEXT_EAE), 
        **kwargs
    )

    ved_dataloader = DataLoader(
        datasets[TaskType.VISION_ED][split], 
        collate_fn=collate_with_tag(ved_collator, tag, TaskType.VISION_ED), 
        **kwargs
    )

    vae_dataloader = DataLoader(
        datasets[TaskType.VISION_EAE][split], 
        collate_fn=collate_with_tag(vae_collator, tag, TaskType.VISION_EAE), 
        **kwargs
    )

    return {
        (f"{tag}-{TaskType.TEXT_ED}", TaskType.TEXT_ED): ted_dataloader, 
        (f"{tag}-{TaskType.TEXT_EAE}", TaskType.TEXT_EAE): tae_dataloader,
        (f"{tag}-{TaskType.VISION_ED}", TaskType.VISION_ED): ved_dataloader, 
        (f"{tag}-{TaskType.VISION_EAE}", TaskType.VISION_EAE): vae_dataloader
    }