import argparse
from datetime import datetime

import numpy as np
from transformers import Trainer, TrainingArguments, AutoTokenizer, EvalPrediction

from config import DatasetMode, config
from dataset.mvsam import MVSAM
from dataset.mvsas import MVSAS
from model.saliency_model import SaliencyModel
from sklearn.metrics import f1_score


def parse_args():
    # 获取当前时间用于默认的output_dir和run_name
    formatted_time = datetime.now().strftime("%Y%m%d_%H%M")
    parser = argparse.ArgumentParser(description="Training script with customizable parameters")
    parser.add_argument("--negative_weight", type=float, default=0.3, help="非显著部分权重")
    # 训练数据集以及预训练模型
    parser.add_argument("--dataset", type=str,
                        default="mvsas",
                        choices=["mvsas", "mvsam"],
                        help="The data set used for training.")
    parser.add_argument("--pretrained_model_path", type=str,
                        default=None,
                        help="The path of the pre-trained model to load.")
    # 训练输出和日志相关参数
    parser.add_argument("--output_dir", type=str,
                        default=f'./results/{formatted_time}',
                        help="The output directory where the model predictions and checkpoints will be written.")
    parser.add_argument("--logging_dir", type=str,
                        default=f'./logs/{formatted_time}',
                        help="The directory for storing logs.")
    parser.add_argument("--best_model_file", type=str,
                        default=f'./save/{formatted_time}',
                        help="Save the path to the optimal model.")
    parser.add_argument("--run_name", type=str,
                        default=formatted_time,
                        help="An optional name for the run.")
    # 训练策略参数
    parser.add_argument("--do_train", action="store_true",
                        default=True,
                        help="Whether to run training.")
    parser.add_argument("--eval_strategy", type=str,
                        default="epoch",
                        choices=["no", "steps", "epoch"],
                        help="The evaluation strategy to use.")
    parser.add_argument("--save_strategy", type=str,
                        default="epoch",
                        choices=["no", "steps", "epoch"],
                        help="The model save strategy to use.")
    parser.add_argument("--logging_strategy", type=str,
                        default="epoch",
                        choices=["no", "steps", "epoch"],
                        help="The logging strategy to use.")
    # 优化器参数
    parser.add_argument("--learning_rate", type=float,
                        default=5e-5,
                        help="The initial learning rate.")
    parser.add_argument("--lr_scheduler_type", type=str,
                        default="reduce_lr_on_plateau",
                        help="The scheduler type to use.")
    parser.add_argument("--lr_scheduler_mode", type=str,
                        default='max',
                        choices=["max", "min"],
                        help="The mode of scheduler.")
    parser.add_argument("--lr_scheduler_patient", type=int,
                        default=10,
                        help="The patient of scheduler.")
    parser.add_argument("--lr_scheduler_min_lr", type=float,
                        default=1e-8,
                        help="The lower bound on the learning rate of of scheduler.")
    parser.add_argument("--lr_scheduler_factor", type=float,
                        default=0.5,
                        help="Factor by which the learning rate will be reduced. new_lr = lr * factor. Default: 0.5.")
    parser.add_argument("--weight_decay", type=float,
                        default=0.01,
                        help="Weight decay for optimization.")
    parser.add_argument("--warmup_steps", type=int,
                        default=500,
                        help="Number of steps for the warmup phase.")
    # 训练规模参数
    parser.add_argument("--num_train_epochs", type=int,
                        default=100,
                        help="Total number of training epochs to perform.")
    parser.add_argument("--per_device_train_batch_size", type=int,
                        default=16,
                        help="Batch size per GPU/CPU for training.")
    parser.add_argument("--per_device_eval_batch_size", type=int,
                        default=16,
                        help="Batch size per GPU/CPU for evaluation.")
    parser.add_argument("--dataloader_num_workers", type=int,
                        default=4,
                        help="Number of workers for the dataloader.")
    # 模型保存和评估参数
    parser.add_argument("--metric_for_best_model", type=str,
                        default="acc",
                        help="The metric to use to compare models.")
    parser.add_argument("--load_best_model_at_end", action="store_true",
                        default=True,
                        help="Whether to load the best model found at the end of training.")
    parser.add_argument("--greater_is_better", action="store_true",
                        default=True,
                        help="Whether a higher value of the metric is better.")
    parser.add_argument("--save_total_limit", type=int,
                        default=3,
                        help="Maximum number of checkpoints to keep.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility.")
    return parser.parse_args()


# 自定义 compute_metrics 函数
def compute_metrics(eval_pred: EvalPrediction, compute_result: bool = False):
    logits, labels = eval_pred.predictions, eval_pred.label_ids
    predictions = np.argmax(logits, axis=-1)

    # 计算当前批次的准确率
    accuracy = np.mean(predictions == labels)
    f1 = f1_score(labels, predictions, average='weighted')

    if compute_result:
        # 在最后一个评估批次，返回全局汇总统计信息
        # 这里可以实现全局统计的计算逻辑，例如累积所有批次的结果并计算整体准确率
        # 由于示例中未提供累积逻辑，以下仅为示意
        return {"acc": accuracy, 'f1': f1}
    else:
        # 返回当前批次的评估结果
        return {"acc": accuracy, 'f1': f1}


def main():
    args = parse_args()

    # 获取TrainingArguments接受的参数列表
    valid_params = set(TrainingArguments.__init__.__code__.co_varnames)
    # 创建只包含有效参数的字典
    valid_args = {k: v for k, v in vars(args).items() if k in valid_params}
    # 创建TrainingArguments实例
    lr_scheduler_kwargs = {"mode": args.lr_scheduler_mode, "patience": args.lr_scheduler_patient,
                           "min_lr": args.lr_scheduler_min_lr, "factor": args.lr_scheduler_factor}
    training_args = TrainingArguments(**valid_args, lr_scheduler_kwargs=lr_scheduler_kwargs)

    # 模型准备部分
    tokenizer = AutoTokenizer.from_pretrained(config.salient_config.backbone_model_name,
                                              local_files_only=config.salient_config.local_file_only)
    # 数据集部分
    if args.dataset == "mvsas":
        train_dataset = MVSAS(tokenizer=tokenizer, mode=DatasetMode.TRAIN)
        eval_dataset = MVSAS(tokenizer=tokenizer, mode=DatasetMode.TEST)
    else:
        train_dataset = MVSAM(tokenizer=tokenizer, mode=DatasetMode.TRAIN)
        eval_dataset = MVSAM(tokenizer=tokenizer, mode=DatasetMode.TEST)

    if args.pretrained_model_path:
        salient_model = SaliencyModel.from_pretrained(args.pretrained_model_path, tokenizer=tokenizer,
                                                      negative_weight=args.negative_weight)
    else:
        salient_model = SaliencyModel(config.salient_config, tokenizer, args.negative_weight)

    trainer = Trainer(
        model=salient_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics
    )

    trainer.train()
    trainer.save_model(args.best_model_file)


if __name__ == '__main__':
    main()
