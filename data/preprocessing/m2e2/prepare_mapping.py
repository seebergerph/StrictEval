import os
import json
import copy
import argparse
import collections


# Following previous work UniCL & CAMEL
SWIG_TO_M2E2_MAPPINGS = {
    "floating": "Movement:Transport", 
    "leading": "Contact:Meet", 
    "cheering": "Conflict:Demonstrate",
    "restraining": "Justice:Arrest-Jail", 
    "bulldozing": "Conflict:Attack", 
    "mourning": "Life:Die",
    "tugging": "Conflict:Attack", 
    "signing": "Contact:Meet", 
    "colliding": "Conflict:Attack",
    "weighing": "Movement:Transport", 
    "sleeping": "Life:Die", 
    "falling": "Life:Die",
    "confronting": "Contact:Meet", 
    "gambling": "Transaction:Transfer-Money",
    "pricking": "Transaction:Transfer-Money"
}


def ace_to_m2e2(file_path):
    with open(file_path, "r") as file:
        m2e2_samples = []
        for line in file:
            m2e2_samples.append(json.loads(line))

    m2e2_event_types = set()
    m2e2_role_types = collections.defaultdict(set)
    for sample in m2e2_samples:
        for event in sample["events"]:
            m2e2_event_types.add(event["type"])
            for argument in event["arguments"]:
                m2e2_role_types[event["type"]].add(argument["type"])

    ace_to_m2e2_ed = dict()
    for event_type in m2e2_event_types:
        ace_to_m2e2_ed[event_type] = event_type

    
    ace_to_m2e2_eae = collections.defaultdict(dict)
    for event_type in m2e2_role_types:
        roles = m2e2_role_types[event_type]
        ace_to_m2e2_eae[event_type] = {role: role for role in roles}

    return {"ED": ace_to_m2e2_ed, "EAE": dict(ace_to_m2e2_eae)}


def swig_to_m2e2(file_path):
    swig_to_m2e2_ed = dict()
    swig_to_m2e2_eae = collections.defaultdict(dict)

    def apply_unicl_mappings(swig_to_m2e2_ed):
        swig_to_m2e2_ed = copy.deepcopy(swig_to_m2e2_ed)

        drop = ['destroying', 'saluting', 'subduing', 'gathering', 
                'ejecting', 'marching', 'aiming', 'confronting',
                'bulldozing']
        for k in drop:
            if k in swig_to_m2e2_ed:
                swig_to_m2e2_ed.pop(k)

        for key, val in SWIG_TO_M2E2_MAPPINGS.items():
            swig_to_m2e2_ed[key] = val
        return swig_to_m2e2_ed

    with open(file_path, "r") as file:
        for line in file:
            fields = line.strip().split()
            swig_verb = fields[0]
            swig_arg = fields[1]
            m2e2_event = fields[2]
            m2e2_arg = fields[3]

            m2e2_event = m2e2_event.replace("||", ":").replace("|", "-")
            if m2e2_event == "Transaction:Transfer-MONEY":
                m2e2_event = "Transaction:Transfer-Money"

            if not swig_verb in swig_to_m2e2_ed: 
                swig_to_m2e2_ed[swig_verb] = m2e2_event

            if not swig_arg in swig_to_m2e2_eae: 
                swig_to_m2e2_eae[m2e2_event][swig_arg] = m2e2_arg

    # Note: use this to apply UniCL label map
    # swig_to_m2e2_ed = apply_unicl_mappings(swig_to_m2e2_ed)
    return {"ED": swig_to_m2e2_ed, "EAE": swig_to_m2e2_eae}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--swig_space_path", type=str, help="Path to the SWIG space file")
    parser.add_argument("--swig_map_path", type=str, help="Path to the SWIG to M2E mapping file")
    parser.add_argument("--m2e2_file_path", type=str, help="Path to the M2E2 text file")
    parser.add_argument("--output_dir", type=str, help="Path to the output folder")
    args = parser.parse_args()

    # ace_to_m2e2_map = ace_to_m2e2(args.m2e2_file_path)
    # with open(os.path.join(args.output_dir, "ace_to_m2e2.json"), "w") as fp:
    #     json.dump(ace_to_m2e2_map, fp, indent=2)

    swig_to_m2e2_map = swig_to_m2e2(args.swig_map_path)
    
    with open(args.swig_space_path, "r") as fp:
        swig_space = json.load(fp)
    for verb in swig_space["verbs"]:
        if not verb in swig_to_m2e2_map["ED"]:
            swig_to_m2e2_map["ED"][verb] = None


    with open(os.path.join(args.output_dir, "swig_to_m2e2.json"), "w") as fp:
        json.dump(swig_to_m2e2_map, fp, indent=2)