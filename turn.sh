#!/bin/bash

dataset="mvsam"
# 定义序列列表
lambda=(0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0)

# 遍历序列列表
for l in "${lambda[@]}"; do
  echo "Processing sequence $l ..."
  # 获取当前时间（格式为 MM-HH）
  time=$(date +"%m-%d-%H")
  prefix_str=${l/./_}
  # 创建以time-lambda命名的目录
  dir_name="experiment/${dataset}/${time}-${prefix_str}"
  # 创建所需目录（可选，防止路径不存在）
  mkdir -p ${dir_name}/checkpoint
  mkdir -p ${dir_name}/log
  # 运行python eval.py命令
  python train.py \
    --negative_weight ${l} \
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
echo "All sequences processed."