#!/bin/bash

ENV_DIR=./venv
PROJECT_DIR=.
cd $PROJECT_DIR

CACHE_DIR=./.cache
mkdir -p $CACHE_DIR
export HF_HOME=$CACHE_DIR

source $ENV_DIR/bin/activate

SEEDS=(24 42 64)
EXP_DIR="baseline"

# Text predictions
for SEED in ${SEEDS[@]}; do
    echo "Predicting for seed $SEED and experiment $EXP_DIR"
    
    python predict.py \
    --seed $SEED --task TED --config config/ted_baseline.yaml \
    --pred_file data/processed/m2e2/m2e2.text.json --out_file text.preds.json \
    --checkpoint TED_model.pt

    python predict.py \
    --seed $SEED --task TAE --config config/tae_baseline.yaml \
    --pred_file experiments/${EXP_DIR}_seed_${SEED}/text.preds.json --out_file text.preds.json \
    --checkpoint TAE_model.pt

    python evaluate.py --tasks TED TAE \
    --predictions_file experiments/${EXP_DIR}_seed_${SEED}/text.preds.json \
    --ground_truth_file data/processed/m2e2/m2e2.text.json \
    --out_file experiments/${EXP_DIR}_seed_${SEED}/results.json
done

# Vision predictions
for SEED in ${SEEDS[@]}; do
    echo "Predicting for seed $SEED and experiment $EXP_DIR"

    python predict.py \
    --seed $SEED --task VED --config config/ved_baseline.yaml \
    --pred_file data/processed/m2e2/m2e2.image.yolov8x-0.8.json --out_file image.preds.json \
    --checkpoint VED_model.pt

    python predict.py \
    --seed $SEED --task VAE --config config/vae_baseline.yaml \
    --pred_file experiments/${EXP_DIR}_seed_${SEED}/image.preds.json --out_file image.preds.json \
    --checkpoint VAE_model.pt

    python evaluate.py --tasks VED VAE \
    --predictions_file experiments/${EXP_DIR}_seed_${SEED}/image.preds.json \
    --ground_truth_file data/processed/m2e2/m2e2.image.json \
    --out_file experiments/${EXP_DIR}_seed_${SEED}/results.json
done

# Multimedia predictions
for SEED in ${SEEDS[@]}; do
    echo "Predicting for seed $SEED and experiment $EXP_DIR"

    python helpers/compute_clip_scores.py \
    --in_file data/processed/m2e2/m2e2.text.json \
    --out_file experiments/${EXP_DIR}_seed_${SEED}/coref.preds.txt \
    --image_dir data/resources/m2e2/image/image \
    --clip_weights openai/clip-vit-base-patch16 \
    --min_similarity 0 \
    --device cuda

    # Note: choose coref method from 'threshold', 'greedy', 'bipartite', 'oracle'
    # Note: oracle requires --gold_file data/processed/m2e2/m2e2.multi.json
    python helpers/predict_multimedia.py \
    --text_preds experiments/${EXP_DIR}_seed_${SEED}/text.preds.json \
    --image_preds experiments/${EXP_DIR}_seed_${SEED}/image.preds.json \
    --coref_preds experiments/${EXP_DIR}_seed_${SEED}/coref.preds.txt \
    --method threshold \
    --min_score 20 \
    --out_file experiments/${EXP_DIR}_seed_${SEED}/multi.preds.json

    python evaluate.py --tasks MEE \
    --predictions_file experiments/${EXP_DIR}_seed_${SEED}/multi.preds.json \
    --ground_truth_file data/processed/m2e2/m2e2.multi.json \
    --out_file experiments/${EXP_DIR}_seed_${SEED}/results.json
done