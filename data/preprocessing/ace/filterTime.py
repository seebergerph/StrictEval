import json
import copy
import argparse


def main(args):
    with open(f"{args.dir}/JMEE_train_filter_no_timevalue.json", "r") as fp:
        train_data = json.load(fp)
        print(f"Train data: {len(train_data)}")

    with open(f"{args.dir}/JMEE_dev_filter_no_timevalue.json", "r") as fp:
        dev_data = json.load(fp)
        print(f"Dev data: {len(dev_data)}")

    with open(f"{args.dir}/JMEE_test_filter_no_timevalue.json", "r") as fp:
        test_data = json.load(fp)
        print(f"Test data: {len(test_data)}")

    train_data_subset = []
    for item in train_data:
        mapped_entitites = []
        for ent in item["golden-entity-mentions"]:
            if not "time" in ent["entity-type"].lower():
                mapped_entitites.append(ent)
        item["golden-entity-mentions"] = mapped_entitites

        mapped_events = []
        for event in item["golden-event-mentions"]:
            event = copy.deepcopy(event)
            event["arguments"] = [arg for arg in event["arguments"] if not "time" in arg["entity-type"].lower()]
            mapped_events.append(event)
        item["golden-event-mentions"] = mapped_events
        train_data_subset.append(item)
    with open(f"{args.dir}/JMEE_train_filter_no_timevalue.json", "w") as fp:
        json.dump(train_data_subset, fp, indent=2)
        print(f"Train data subset: {len(train_data_subset)}")


    dev_data_subset = []
    for item in dev_data:
        mapped_entitites = []
        for ent in item["golden-entity-mentions"]:
            if not "time" in ent["entity-type"].lower():
                mapped_entitites.append(ent)
        item["golden-entity-mentions"] = mapped_entitites

        mapped_events = []
        for event in item["golden-event-mentions"]:
            event = copy.deepcopy(event)
            event["arguments"] = [arg for arg in event["arguments"] if not "time" in arg["entity-type"].lower()]
            mapped_events.append(event)
        item["golden-event-mentions"] = mapped_events
        dev_data_subset.append(item)
    with open(f"{args.dir}/JMEE_dev_filter_no_timevalue.json", "w") as fp:
        json.dump(dev_data_subset, fp, indent=2)
        print(f"Dev data subset: {len(dev_data_subset)}")


    test_data_subset = []
    for item in test_data:
        mapped_entitites = []
        for ent in item["golden-entity-mentions"]:
            if not "time" in ent["entity-type"].lower():
                mapped_entitites.append(ent)
        item["golden-entity-mentions"] = mapped_entitites

        mapped_events = []
        for event in item["golden-event-mentions"]:
            event = copy.deepcopy(event)
            event["arguments"] = [arg for arg in event["arguments"] if not "time" in arg["entity-type"].lower()]
            mapped_events.append(event)
        item["golden-event-mentions"] = mapped_events
        test_data_subset.append(item)
    with open(f"{args.dir}/JMEE_test_filter_no_timevalue.json", "w") as fp:
        json.dump(test_data_subset, fp, indent=2)
        print(f"Dev data subset: {len(test_data_subset)}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', type=str, required=True, help="Path of ACE2005 English data")
    args = parser.parse_args()
    main(args)