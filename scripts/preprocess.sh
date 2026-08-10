#!/bin/bash

export ACE_TO_M2E2_FILE=data/preprocessing/m2e2/metadata/ace_to_m2e2.json
export SWIG_TO_M2E2_FILE=data/preprocessing/m2e2/metadata/swig_to_m2e2.json
export SWIG_TO_M2E2_UNICL_FILE=data/preprocessing/m2e2/metadata/swig_to_m2e2.unicl.json

### Preprocess M2E2 dataset

export M2E2_INPUT_DIR=data/resources/m2e2/annotations
export M2E2_OUTPUT_DIR=data/processed/m2e2
export M2E2_IMAGE_DIR=data/resources/m2e2/image/image

python -m data.preprocessing.m2e2.preprocess_m2e2 \
--input_dir $M2E2_INPUT_DIR \
--output_dir $M2E2_OUTPUT_DIR \
--image_dir $M2E2_IMAGE_DIR

python -m data.get_data_statistics \
--input_file $M2E2_OUTPUT_DIR/m2e2.text.json \
--is_text

python -m data.get_data_statistics \
--input_file $M2E2_OUTPUT_DIR/m2e2.image.json \
--is_image

###

### Preprocess ACE dataset

export ACE_TRAIN_FILE=data/resources/ace/JMEE_train_filter_no_timevalue.json
export ACE_DEV_FILE=data/resources/ace/JMEE_dev_filter_no_timevalue.json
export ACE_TEST_FILE=data/resources/ace/JMEE_test_filter_no_timevalue.json

python -m data.preprocessing.ace.main \
--dir data/resources/ace \
--data data/resources/ace_2005_td_v7/data/English \
--nlp stanford-corenlp-full-2018-10-05

python -m data.preprocessing.ace.filterTime \
--dir data/resources/ace

python -m data.preprocessing.m2e2.preprocess_ace \
--train_file $ACE_TRAIN_FILE \
--dev_file $ACE_DEV_FILE \
--test_file $ACE_TEST_FILE \
--alignment $ACE_TO_M2E2_FILE \
--output_dir $M2E2_OUTPUT_DIR

python -m data.get_data_statistics \
--input_file $M2E2_OUTPUT_DIR/ace.train.json \
--is_text

python -m data.get_data_statistics \
--input_file $M2E2_OUTPUT_DIR/ace.dev.json \
--is_text

python -m data.get_data_statistics \
--input_file $M2E2_OUTPUT_DIR/ace.test.json \
--is_text

###

### Preprocess SWIG dataset

export SWIG_INPUT_DIR=data/resources/swig

# Note: use this to use original label alignment (M2E2)
python -m data.preprocessing.m2e2.preprocess_swig \
--input_dir $SWIG_INPUT_DIR \
--alignment $SWIG_TO_M2E2_FILE \
--output_dir $M2E2_OUTPUT_DIR

python -m data.get_data_statistics \
--input_file $M2E2_OUTPUT_DIR/swig.train.json \
--is_image

python -m data.get_data_statistics \
--input_file $M2E2_OUTPUT_DIR/swig.dev.json \
--is_image

python -m data.get_data_statistics \
--input_file $M2E2_OUTPUT_DIR/swig.test.json \
--is_image

# Note: use this to use other label alignment (e.g., UniCL)
# python -m data.preprocessing.m2e2.preprocess_swig \
# --input_dir $SWIG_INPUT_DIR \
# --alignment $SWIG_TO_M2E2_UNICL_FILE \
# --postfix unicl \
# --output_dir $M2E2_OUTPUT_DIR

# python -m data.get_data_statistics \
# --input_file $M2E2_OUTPUT_DIR/swig.train.unicl.json \
# --is_image

# python -m data.get_data_statistics \
# --input_file $M2E2_OUTPUT_DIR/swig.dev.unicl.json \
# --is_image

# python -m data.get_data_statistics \
# --input_file $M2E2_OUTPUT_DIR/swig.test.unicl.json \
# --is_image

###

### Populate candidates

python -m helpers.populate_objects \
--in_file $M2E2_OUTPUT_DIR/m2e2.image.json \
--out_file $M2E2_OUTPUT_DIR/m2e2.image.yolov8x-0.8.json \
--image_dir $M2E2_IMAGE_DIR \
--yolo_weights yolov8x.pt \
--min_confidence 0.8

###