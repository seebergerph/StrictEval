import os
import json
import argparse
import pandas as pd

from data.preprocessing.model import TextInstance
from data.preprocessing.model import ImageInstance


def convert_text_samples(samples):
    instances = []
    for sample in samples:
        text = sample["sentence"]
        tokens = sample["words"]
        images = sample["image"]
        wnd_id = sample["sentence_id"]
        doc_id = "_".join(wnd_id.split("_")[:-1])

        running_entity_id = 0
        running_event_id = 0
        running_argument_id = 0

        # Entities
        entities = []
        entity_span_map = {}
        for entity_mention in sample.get("golden-entity-mentions", []):
            entity_item = {
                "id": f"{wnd_id}_E{running_entity_id}",
                "type": entity_mention["entity-type"], 
                "start": entity_mention["start"], 
                "end": entity_mention["end"],
                "text": entity_mention["text"], 
            }
            entities.append(entity_item)
            entity_span = (entity_item["start"], entity_item["end"])
            entity_span_map[entity_span] = entity_item
            running_entity_id += 1

        # Events
        events = []
        for event_mention in sample.get("golden-event-mentions", []):
            event_item = {
                "id": f"{wnd_id}_EVT{running_event_id}",
                "type": event_mention["event_type"],
                "start": event_mention["trigger"]["start"],
                "end": event_mention["trigger"]["end"],
                "text": event_mention["trigger"]["text"],
                "arguments": []
            }

            # Arguments
            for argument_mention in event_mention.get("arguments", []):
                argument_span = (argument_mention["start"], argument_mention["end"])
                argument_entity = entity_span_map[argument_span]

                argument_item = {
                    "id": f"{wnd_id}_ARG{running_argument_id}",
                    "type": argument_mention["role"],
                    "start": argument_mention["start"],
                    "end": argument_mention["end"],
                    "text": argument_entity["text"],
                    "entity": argument_entity["id"]
                }
                event_item["arguments"].append(argument_item)
                running_argument_id += 1

            events.append(event_item)
            running_event_id += 1

        instance = TextInstance(
            doc_id=doc_id,
            wnd_id=wnd_id,
            text=text,
            tokens=tokens,
            events=events,
            entities=entities,
            images=images,
            language="en"
        )
        instances.append(instance._asdict())
    return instances


def convert_image_samples(samples, doc_to_texts):
    instances = []
    for image, sample in samples.items():
        if not ".jpg" in image: image += ".jpg"
        wnd_id = image.split(".jpg")[0]
        doc_id = "_".join(wnd_id.split("_")[:-1])

        running_event_id = 0
        running_object_id = 0

        # Events
        events = []
        objects = []
        if sample.get("event_type"):
            event_item = {
                "id": f"{doc_id}_{wnd_id}_event_{running_event_id}",
                "type": sample["event_type"],
                "arguments": []
            }

            # Arguments & Objects
            for object_type, object_mentions in sample.get("role", {}).items():
                for object_mention in object_mentions:
                    argument_item = {
                        "id": f"{doc_id}_{wnd_id}_argument_{running_object_id}",
                        "type": object_type,
                        "bbox": object_mention[1:]
                    }
                    event_item["arguments"].append(argument_item)

                    object_item = {
                        "id": f"{doc_id}_{wnd_id}_object_{running_object_id}",
                        "type": "UNK",
                        "bbox": object_mention[1:]
                    }
                    objects.append(object_item)
                    running_object_id += 1

            events.append(event_item)
            running_event_id += 1

        instance = ImageInstance(
            doc_id=doc_id,
            wnd_id=wnd_id,
            image=image,
            events=events,
            objects=objects,
            texts=doc_to_texts.get(doc_id, []),
            language="en"
        ) 
        instances.append(instance._asdict())
    return instances


def convert_multimedia_samples(text_instances, image_instances, corefs):
    text_instances = {item["wnd_id"]: item for item in text_instances}
    image_instances = {item["wnd_id"]: item for item in image_instances}

    instances = []
    for sent_id, image, event_type in corefs:
        image_id = image.split(".jpg")[0]
        text_item = text_instances[sent_id]
        image_item = image_instances[image_id]

        text_events = [e for e in text_item["events"] if e["type"] == event_type]
        image_events = [e for e in image_item["events"] if e["type"] == event_type]
        if len(text_events) == 0 or len(image_events) == 0:
            print(f"Warning: No events found for {sent_id} and {image_id} with type {event_type}")
            print(text_events)
            print(image_events)
            continue

        if len(text_events) > 1 or len(image_events) > 1:
            print(f"Warning: Multiple events found for {sent_id} and {image_id} with type {event_type}")
            print(text_events)
            print(image_events)

        instance = {
            "doc_id": text_item["doc_id"],
            "text_id": sent_id,
            "image_id": image_id,
            "event_type": event_type,
            "text_event": text_events[0],
            "image_event": image_events[0],
            "text_item": text_item,
            "image_item": image_item,
            "language": "en"
        }
        instances.append(instance)
    return instances


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess M2E2 dataset")
    parser.add_argument("--input_dir", type=str, required=True, help="Path to the input folder")
    parser.add_argument("--output_dir", type=str, required=True, help="Path to the output folder")
    parser.add_argument("--image_dir", type=str, required=True, help="Path to the image folder")
    args = parser.parse_args()

    print("### Preprocessing M2E2 dataset")

    ### Load files

    with open(os.path.join(args.input_dir, "text_only_event.json"), "r") as infile: 
        text_only_samples = json.load(infile)
    print(f"Loaded {len(text_only_samples)} text-only samples.")

    with open(os.path.join(args.input_dir, "text_multimedia_event.json"), "r") as infile: 
        text_multi_samples = json.load(infile)
    print(f"Loaded {len(text_multi_samples)} text-multi samples.")

    with open(os.path.join(args.input_dir, "image_only_event.json"), "r") as infile: 
        image_only_samples = json.load(infile)
    print(f"Loaded {len(image_only_samples)} image-only samples.")

    with open(os.path.join(args.input_dir, "image_multimedia_event.json"), "r") as infile: 
        image_multi_samples = json.load(infile)
    print(f"Loaded {len(image_multi_samples)} image-multi samples.")

    with open(os.path.join(args.input_dir, "crossmedia_coref.txt"), "r") as infile:
        crossmedia_samples = [line.strip().split("\t") for line in infile.readlines()]
    print(f"Loaded {len(crossmedia_samples)} crossmedia samples.")

    ### Convert text samples

    text_only_instances = convert_text_samples(text_only_samples)
    text_multi_instances = convert_text_samples(text_multi_samples)
    text_instances = text_only_instances + text_multi_instances

    # Merge multiple annotations (for ~38 sentences)
    text_instances_by_id = {}
    for inst in text_instances:
        identifier = (inst["doc_id"], inst["wnd_id"])
        if identifier not in text_instances_by_id:
            text_instances_by_id[identifier] = inst
        else:
            text_instances_by_id[identifier]["events"].extend(inst["events"])
    text_instances = list(text_instances_by_id.values())

    ### Convert image samples
    doc_to_texts = {}
    for text_instance in text_instances:
        doc_id = text_instance["doc_id"]
        doc_to_texts.setdefault(doc_id, []).append(text_instance["text"])

    image_only_instances = convert_image_samples(image_only_samples, doc_to_texts)
    image_multi_instances = convert_image_samples(image_multi_samples, doc_to_texts)
    image_instances = image_only_instances + image_multi_instances

    # Get images without events
    images_wo_event = {}
    images_w_event = set([sample["image"] for sample in image_instances])
    for image in os.listdir(args.image_dir):
        if not image in images_w_event and not image in images_wo_event:
            images_wo_event[image] = {}

    image_wo_event_instances = convert_image_samples(images_wo_event, doc_to_texts)
    image_instances = image_instances + image_wo_event_instances

    ### Convert multimedia samples
    multimedia_instances = convert_multimedia_samples(
        text_multi_instances, image_multi_instances, crossmedia_samples
    )

    ### Labels

    ontology = dict()
    for dt in text_instances + image_instances:
        for event in dt["events"]:
            if not event["type"] in ontology:
                ontology[event["type"]] = {"roles": set()}

            for argument in event["arguments"]:
                ontology[event["type"]]["roles"].add(argument["type"])

    for k, v in ontology.items():
        v["roles"] = sorted(list(v["roles"]))

    ### Save samples

    print(f"Saving ontology to {args.output_dir}")
    print(f"Saving {len(text_instances)} text instances to {args.output_dir}")
    print(f"Saving {len(image_instances)} image instances to {args.output_dir}")
    print(f"Saving {len(multimedia_instances)} multimedia instances to {args.output_dir}")

    os.makedirs(args.output_dir, exist_ok=True)
    json.dump(ontology, open(os.path.join(args.output_dir, "ontology.json"), "w"), indent=2)
    pd.DataFrame(text_instances).to_json(os.path.join(args.output_dir, "m2e2.text.json"), orient="records", lines=True)
    pd.DataFrame(image_instances).to_json(os.path.join(args.output_dir, "m2e2.image.json"), orient="records", lines=True)
    pd.DataFrame(multimedia_instances).to_json(os.path.join(args.output_dir, "m2e2.multi.json"), orient="records", lines=True)