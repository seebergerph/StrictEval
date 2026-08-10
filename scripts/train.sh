#!/bin/bash

ENV_DIR=./venv
PROJECT_DIR=.
cd $PROJECT_DIR

CACHE_DIR=./.cache
mkdir -p $CACHE_DIR
export HF_HOME=$CACHE_DIR

source $ENV_DIR/bin/activate

SEEDS=(24 42 64)

# Text models
for SEED in ${SEEDS[@]}; do
    python train.py --config config/ted_baseline.yaml --seed $SEED
    python train.py --config config/tae_baseline.yaml --seed $SEED
done

# Vision models
for SEED in ${SEEDS[@]}; do
    python train.py --config config/ved_baseline.yaml --seed $SEED
    python train.py --config config/vae_baseline.yaml --seed $SEED
done