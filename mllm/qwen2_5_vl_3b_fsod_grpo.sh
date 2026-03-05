#!/bin/bash

set -x

MODEL_PATH=Qwen/Qwen2.5-VL-3B-Instruct  # replace it with your local file path

python3 -m verl.trainer.main \
    config=/home/npalghat/EasyR1/mllm/config.yaml \
    data.train_files=aicognition/sharegpt4v_rl@train \
    data.val_files=aicognition/sharegpt4v_rl@valid \
    worker.actor.model.model_path=${MODEL_PATH} \
    trainer.experiment_name=qwen2_5_vl_3b_od_v3_grpo \
    trainer.n_gpus_per_node=8
