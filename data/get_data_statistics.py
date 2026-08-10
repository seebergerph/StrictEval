import json
from argparse import ArgumentParser
from collections import defaultdict

            
def get_text_statistics(input_file):
    with open(input_file) as fp:
        lines = fp.readlines()
    data = [json.loads(l) for l in lines]
    
    max_len = 0
    doc_ids = set()
    event_type_count = defaultdict(int)
    role_type_count = defaultdict(int)

    for dt in data:
        max_len = max(max_len, len(dt["tokens"]))
        doc_ids.add(dt["doc_id"])
        for event in dt["events"]:
            event_type_count[event["type"]] += 1
            for argument in event["arguments"]:
                role_type_count[argument["type"]] += 1
    
    print(f"Max Tokens: {max_len}")
    print(f"Docs: {len(doc_ids)}")
    print(f"Instances: {len(data)}")
    print(f"Event Types: {len(event_type_count)}")
    print(f"Events: {sum(event_type_count.values())}")
    print(f"Role Types: {len(role_type_count)}")
    print(f"Arguments: {sum(role_type_count.values())}")


def get_image_statistics(input_file):
    with open(input_file) as fp:
        lines = fp.readlines()
    data = [json.loads(l) for l in lines]

    doc_ids = set()
    event_type_count = defaultdict(int)
    role_type_count = defaultdict(int)

    for dt in data:
        doc_ids.add(dt["doc_id"])
        for event in dt["events"]:
            event_type_count[event["type"]] += 1
            for argument in event["arguments"]:
                role_type_count[argument["type"]] += 1

    print(f"No. of Docs: {len(doc_ids)}")
    print(f"No. of Instances: {len(data)}")
    print(f"No. of Event Types: {len(event_type_count)}")
    print(f"No. of Events: {sum(event_type_count.values())}")
    print(f"No. of Role Types: {len(role_type_count)}")
    print(f"No. of Arguments: {sum(role_type_count.values())}")

    
if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--input_file", type=str, required=True, help="Path to the input file")
    parser.add_argument("--is_text", action="store_true", help="Whether is text dataset")
    parser.add_argument("--is_image", action="store_true", help="Whether is image dataset")
    args = parser.parse_args()

    print(f"### Getting Data Statistics")
    print(f"## File: {args.input_file}")

    if args.is_image: get_image_statistics(args.input_file)
    elif args.is_text: get_text_statistics(args.input_file)