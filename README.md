# StrictEval: Evaluation Pitfalls and Challenges in Multimedia Event Extraction

This repository contains the preprocessing, baseline models, prediction pipeline, and evaluation code for the ACL 2026 paper [Evaluation Pitfalls and Challenges in Multimedia Event Extraction](https://aclanthology.org/2026.acl-long.1426/).

The code focuses on strict and reproducible evaluation for multimedia event extraction (MEE). It supports text-only event detection and argument extraction, image-only event detection and argument extraction, and the final multimedia evaluation that combines text, image, and cross-modal coreference predictions.

## Tasks

| Task | Name | Description |
| --- | --- | --- |
| `TED` | Text Event Detection | Detect event triggers and event types in text. |
| `TAE` | Text Argument Extraction | Assign argument roles to textual entity candidates for a given text event. |
| `VED` | Vision Event Detection | Predict event types from images. |
| `VAE` | Vision Argument Extraction | Assign argument roles to object bounding boxes for a given image event. |
| `MEE` | Multimedia Event Extraction | Predict cross-modal event coreferences and combine to predictions. |

## Setup

Create a Python (>= 3.12) environment and install the project dependencies:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Download the [stanford CoreNLP](https://stanfordnlp.github.io/CoreNLP/) and [ultralytics YOLO](https://docs.ultralytics.com/models/yolov8) weights for ACE preprocessing and object candidate generation, respectively.

## Data

This code requires [ACE2005 English](https://catalog.ldc.upenn.edu/LDC2006T06), [SWiG](https://prior.allenai.org/projects/gsr), and [M2E2](https://github.com/limanling/m2e2) resources to be obtained separately according to their original licenses and placed under `data/resources/`. Expected resource layout:

```text
data/resources/
  ace/
    JMEE_train_filter_no_timevalue.json # Result of parsing
    JMEE_dev_filter_no_timevalue.json # Result of parsing
    JMEE_test_filter_no_timevalue.json # Result of parsing
  ace_2005_td_v7/
    data/English/...
  m2e2/
    annotations/
      text_only_event.json
      text_multimedia_event.json
      image_only_event.json
      image_multimedia_event.json
      crossmedia_coref.txt
    image/image/...
  swig/
    imsitu_space.json
    train.json
    dev.json
    test.json
    images/...
```

The preprocessing pipeline writes all required processed JSONL files to `data/processed/m2e2/`, including:

```text
ontology.json
ace.train.json
ace.dev.json
ace.test.json
swig.train.json
swig.dev.json
swig.test.json
m2e2.text.json
m2e2.image.json
m2e2.multi.json
```

### Preprocessing

Run the full preprocessing script after placing the raw resources:

```bash
bash scripts/preprocess.sh
```

The script converts M2E2 annotations, maps ACE text events to the M2E2 ontology, maps SWiG visual events to the M2E2 ontology, and prints basic dataset statistics.

For evaluation with detected image objects, create an object-candidate version of the M2E2 image file, for example:

```bash
python helpers/populate_objects.py \
  --in_file data/processed/m2e2/m2e2.image.json \
  --out_file data/processed/m2e2/m2e2.image.yolov8x-0.8.json \
  --image_dir data/resources/m2e2/image/image \
  --yolo_weights yolov8x.pt \
  --min_confidence 0.8
```

Most previous work uses ground truth entities as text candidates. However, you can also populate your predicted entities such as in:

```bash
python helpers/populate_entities.py \
  --in_file data/processed/m2e2/m2e2.text.json \
  --out_file data/processed/m2e2/m2e2.text.my-entities.json \
  --corenlp_weights stanford-corenlp-full-2018-10-05
```

## Training

Run baseline training of the ACL article:

```bash
bash scripts/train.sh
```

## Prediction & Evaluation

Run baseline evaluation of the ACL article:

```bash
bash scripts/evaluate.sh
```

## Prediction Format

Input and output files are JSONL files. Text instances contain sentence-level fields such as `doc_id`, `wnd_id`, `tokens`, `entities`, and `events`. Image instances contain `doc_id`, `wnd_id`, `image`, `objects`, and `events`. Multimedia instances connect a text window and image through `text_id`, `image_id`, `event_type`, `text_event`, and `image_event`. Bounding boxes use `xyxy` coordinates: `[x1, y1, x2, y2]`.

## Citation

If you find this work useful, we appreciate citing the following work :)

```bibtex
@inproceedings{seeberger-etal-2026-evaluation,
    title = "Evaluation Pitfalls and Challenges in Multimedia Event Extraction",
    author = "Seeberger, Philipp and Freisinger, Steffen and Bocklet, Tobias and Riedhammer, Korbinian",
    editor = "Liakata, Maria and Moreira, Viviane P. and Zhang, Jiajun and Jurgens, David",
    booktitle = "Proceedings of the 64th Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)",
    month = jul,
    year = "2026",
    address = "San Diego, California, United States",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.acl-long.1426/",
    doi = "10.18653/v1/2026.acl-long.1426",
    pages = "30885--30900",
}
```