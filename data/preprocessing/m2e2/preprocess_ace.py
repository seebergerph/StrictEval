import os
import json
import argparse
import pandas as pd
from data.preprocessing.model import TextInstance


def normalize_role(event_type, role):
    if event_type == "Personnel:Elect" and role == "Entity":
        role = "Agent"
    if event_type == "Justice:Appeal" and role == "Plaintiff":
        role = "Defendant"
    if event_type == "Life:Die" and role == "Person":
        role = "Victim"
    if event_type == "Conflict:Attack" and role == "Victim":
        role = "Target"
    if event_type == "Conflict:Attack" and role == "Agent":
        role = "Attacker"
    if event_type == "Movement:Transport" and role == "Victim":
        role = "Artifact"
    if event_type == "Movement:Transport" and role == "Place":
        role = "Destination"
    return role


def convert_text_samples(samples, alignments, start_idx):
    instances = []
    for i, sample in enumerate(samples, start=start_idx):
        doc_id = sample["doc_id"]
        wnd_id = sample["sent_id"]
        text = sample["sentence"]
        tokens = sample["words"]

        running_entity_id = 0
        running_event_id = 0
        running_argument_id = 0

        # Entities
        entities = []
        for entity_mention in sample.get("golden-entity-mentions", []):
            entity_item = {
                "id": f"{wnd_id}_E{running_entity_id}",
                "type": entity_mention["entity-type"], 
                "start": entity_mention["start"], 
                "end": entity_mention["end"],
                "text": entity_mention["text"], 
            }
            entities.append(entity_item)
            running_entity_id += 1

        # Events
        events = []
        negative_events = []
        for event_mention in sample.get("golden-event-mentions", []):
            event_type = alignments["events"].get(event_mention["event_type"], None)

            out_of_domain_event = False
            if event_type is None: 
                out_of_domain_event = True
                event_type = event_mention["event_type"]

            event_item = {
                "id": f"{wnd_id}_EVT{running_event_id}",
                "type": event_type,
                "start": event_mention["trigger"]["start"],
                "end": event_mention["trigger"]["end"],
                "text": event_mention["trigger"]["text"],
                "arguments": []
            }

            # Arguments
            for argument_mention in event_mention.get("arguments", []):
                argument_role = normalize_role(event_item["type"], argument_mention["role"])
                if not out_of_domain_event:
                    argument_role = alignments["roles"][event_type].get(argument_role, "O")

                if argument_role != "O":
                    argument_item = {
                        "id": f"{wnd_id}_ARG{running_argument_id}",
                        "type": argument_role,
                        "start": argument_mention["start"],
                        "end": argument_mention["end"],
                        "text": argument_mention["text"]
                    }
                    event_item["arguments"].append(argument_item)
                    running_argument_id += 1

            if out_of_domain_event:
                negative_events.append(event_item)
            else:
                events.append(event_item)
            running_event_id += 1

        instance = TextInstance(
            doc_id=doc_id,
            wnd_id=wnd_id,
            text=text,
            tokens=tokens,
            events=events,
            entities=entities,
            images=[],
            negative_events=negative_events,
            language="en"
        )
        instances.append(instance._asdict())
    return instances


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess M2E2 dataset")
    parser.add_argument("--train_file", type=str, required=True, help="Path to the train file")
    parser.add_argument("--dev_file", type=str, required=True, help="Path to the dev file")
    parser.add_argument("--test_file", type=str, required=True, help="Path to the test file")
    parser.add_argument("--alignment", type=str, required=True, help="Path to the alignment file")
    parser.add_argument("--output_dir", type=str, required=True, help="Path to the output folder")
    args = parser.parse_args()

    print("### Preprocessing ACE dataset")

    ### Load files

    with open(args.alignment, "r") as infile:
        alignments = json.load(infile)
    print(f"Loaded ACE to M2E2 alignment file.")

    with open(args.train_file, "r") as infile: 
        train_sentences = json.load(infile)
    print(f"Loaded {len(train_sentences)} train samples.")

    with open(args.dev_file, "r") as infile: 
        dev_sentences = json.load(infile)
    print(f"Loaded {len(dev_sentences)} dev samples.")

    with open(args.test_file, "r") as infile: 
        test_sentences = json.load(infile)
    print(f"Loaded {len(test_sentences)} test samples.")

    ### Convert samples

    train_text_instances = convert_text_samples(train_sentences, alignments, start_idx=1)
    dev_text_instances = convert_text_samples(dev_sentences, alignments, start_idx=len(train_text_instances)+1)
    test_text_instances = convert_text_samples(test_sentences, alignments, start_idx=len(train_text_instances)+len(dev_text_instances)+1)

    ### Save samples

    print(f"Saving {len(train_text_instances)} train text instances to {args.output_dir}")
    print(f"Saving {len(dev_text_instances)} dev text instances to {args.output_dir}")
    print(f"Saving {len(test_text_instances)} test text instances to {args.output_dir}")

    os.makedirs(args.output_dir, exist_ok=True)
    pd.DataFrame(train_text_instances).to_json(os.path.join(args.output_dir, "ace.train.json"), orient="records", lines=True)
    pd.DataFrame(dev_text_instances).to_json(os.path.join(args.output_dir, "ace.dev.json"), orient="records", lines=True)
    pd.DataFrame(test_text_instances).to_json(os.path.join(args.output_dir, "ace.test.json"), orient="records", lines=True)