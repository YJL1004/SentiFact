#!/bin/bash

dataset="mvsas"
# 定义序列列表
seeds=(42 123 3407)

# 遍历序列列表
for s in "${seeds[@]}"; do
  echo "Processing seed $s ..."
  # 创建以time-lambda命名的目录
  dir_name="experiment/${dataset}/seed_${s}"
  # 创建所需目录（可选，防止路径不存在）
  mkdir -p ${dir_name}/checkpoint
  mkdir -p ${dir_name}/log
  # 运行python eval.py命令
  python train.py \
    --negative_weight 0.3 \
    --dataset ${dataset} \
    --num_train_epochs 25 \
    --lr_scheduler_patient 5 \
    --lr_scheduler_factor 0.1 \
    --learning_rate 0.00001 \
    --warmup_steps 100 \
    --output_dir ${dir_name}/checkpoint \
    --logging_dir ${dir_name}/log \
    --best_model_file ${dir_name}/best_model
done
echo "All seed processed."