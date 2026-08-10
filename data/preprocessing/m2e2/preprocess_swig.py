import os
import json
import argparse
import collections
import pandas as pd

from data.preprocessing.model import ImageInstance
FIX_ROLE_NAMES = {"sources": "source"}


def validate_bboxes(bboxes):
    # [x1, y1, x2, y2]
    for bbox in bboxes:
        if not any([val == -1 for val in bbox]):
            if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
                return False
    return True


def convert_image_samples(samples, space, alignments):
    instances = []
    for image, sample in samples.items():
        wnd_id = ".".join(image.split(".")[:-1])
        doc_id = ".".join(image.split(".")[:-1])

        verb = sample["verb"]
        annotations = sample["bb"]
        event_type = alignments["ED"].get(verb, None)


        running_event_id = 0
        running_argument_id = 0
        running_object_id = 0

        if not validate_bboxes(list(annotations.values())):
            print(f"Skipping {image} due to invalid bounding boxes.")
            continue

        # Events
        events = []
        objects = []
        negative_events = []

        out_of_domain_event = False
        if not event_type:
            out_of_domain_event = True
        
        event_item = {
            "id": f"{wnd_id}_EVT{running_event_id}",
            "type": event_type,
            "arguments": []
        }

        noun_ids = collections.defaultdict(list)
        for frame in sample["frames"]:
            for key, text in frame.items():
                if text != "":
                    noun_ids[FIX_ROLE_NAMES.get(key, key)].append(text)
        noun_ids = {key: texts for key, texts in noun_ids.items()}

        # Arguments & Objects
        for object_type, object_mention in annotations.items():
            if any([val == -1 for val in object_mention]): continue
            object_role = FIX_ROLE_NAMES.get(object_type, object_type)

            # Get object noun (textual description)
            noun_id = noun_ids.get(object_role, [""])[0]
            noun_gloss = space["nouns"].get(noun_id, {"gloss": [""]})["gloss"]
            noun_text = noun_gloss[0]

            if out_of_domain_event:
                object_role = object_type
            else:
                object_role = alignments["EAE"][event_type].get(object_role, "O")

            if object_role != "O":
                argument_item = {
                    "id": f"{wnd_id}_ARG{running_argument_id}",
                    "type": object_role,
                    "bbox": object_mention,
                    "text": noun_text
                }
                event_item["arguments"].append(argument_item)
                running_argument_id += 1

        if event_type:
            events.append(event_item)
        else:
            negative_events.append(event_item)

        running_event_id += 1

        for object_type, object_mention in annotations.items():
            if any([val == -1 for val in object_mention]): continue

            object_item = {
                "id": f"{wnd_id}_O{running_object_id}",
                "type": "UNK",
                "bbox": object_mention
            }
            objects.append(object_item)
            running_object_id += 1

        instance = ImageInstance(
            doc_id=doc_id,
            wnd_id=wnd_id,
            image=image,
            events=events,
            objects=objects,
            texts=[],
            negative_events=negative_events,
            language="en"
        )
        instances.append(instance._asdict())
    return instances


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess SWiG dataset")
    parser.add_argument("--input_dir", type=str, required=True, help="Path to the input folder")
    parser.add_argument("--alignment", type=str, required=True, help="Path to the alignment file")
    parser.add_argument("--postfix", type=str, required=False, help="Postfix for the output files")
    parser.add_argument("--output_dir", type=str, required=True, help="Path to the output folder")
    args = parser.parse_args()

    print("### Preprocessing SWiG dataset")

    ### Load files

    with open(args.alignment, "r") as infile:
        alignments = json.load(infile)
    print(f"Loaded SWiG to M2E2 alignment file.")

    with open(os.path.join(args.input_dir, "imsitu_space.json"), "r") as infile: 
        swig_space = json.load(infile)
    print(f"Loaded SWiG space file.")

    with open(os.path.join(args.input_dir, "train.json"), "r") as infile: 
        train_image_samples = json.load(infile)
    print(f"Loaded {len(train_image_samples)} train samples.")

    with open(os.path.join(args.input_dir, "dev.json"), "r") as infile: 
        dev_image_samples = json.load(infile)
    print(f"Loaded {len(dev_image_samples)} dev samples.")

    with open(os.path.join(args.input_dir, "test.json"), "r") as infile: 
        test_image_samples = json.load(infile)
    print(f"Loaded {len(test_image_samples)} test samples.")
    
    ### Convert samples

    train_image_instances = convert_image_samples(train_image_samples, swig_space, alignments)
    dev_image_instances = convert_image_samples(dev_image_samples, swig_space, alignments)
    test_image_instances = convert_image_samples(test_image_samples, swig_space, alignments)

    ### Save samples

    print(f"Saving {len(train_image_instances)} train image instances to {args.output_dir}")
    print(f"Saving {len(dev_image_instances)} dev image instances to {args.output_dir}")
    print(f"Saving {len(test_image_instances)} test image instances to {args.output_dir}")

    os.makedirs(args.output_dir, exist_ok=True)
    train_out_file = f"swig.train.{args.postfix}.json" if args.postfix else "swig.train.json"
    dev_out_file = f"swig.dev.{args.postfix}.json" if args.postfix else "swig.dev.json"
    test_out_file = f"swig.test.{args.postfix}.json" if args.postfix else "swig.test.json"
    pd.DataFrame(train_image_instances).to_json(os.path.join(args.output_dir, train_out_file), orient="records", lines=True)
    pd.DataFrame(dev_image_instances).to_json(os.path.join(args.output_dir, dev_out_file), orient="records", lines=True)
    pd.DataFrame(test_image_instances).to_json(os.path.join(args.output_dir, test_out_file), orient="records", lines=True)