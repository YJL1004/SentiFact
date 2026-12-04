import argparse

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer

from config import DatasetMode
from dataset.mvsam import MVSAM
from dataset.mvsas import MVSAS
from model.saliency_config import SaliencyConfig
from model.saliency_model import SaliencyModel
import torch.nn.functional as F
import pandas as pd  # <<< 修改处

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", type=str, default=None, required=True, help="还原检查点的路径")
# 训练数据集以及预训练模型
parser.add_argument("--dataset", type=str, default="mvsas", choices=["mvsas", "mvsam"],
                    help="The data set used for training.")
parser.add_argument("--negative_weight", type=float, default=0.3, help="非显著部分权重")
parser.add_argument("--batch_size", type=int, default=16, help="batch大小")
parser.add_argument("--num_workers", type=int, default=8, help="读取进程数量")
parser.add_argument("--cuda", action="store_true", help="是否使用GPU")
args = parser.parse_args()


def main():
    model_config = SaliencyConfig.from_pretrained(args.ckpt)
    tokenizer = AutoTokenizer.from_pretrained(model_config.backbone_model_name)
    salient_model = SaliencyModel.from_pretrained(args.ckpt, tokenizer=tokenizer,
                                                  negative_weight=args.negative_weight)
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    salient_model = salient_model.to(device)

    if args.dataset == "mvsas":
        eval_dataset = MVSAS(tokenizer=tokenizer, mode=DatasetMode.TEST)
    else:
        eval_dataset = MVSAM(tokenizer=tokenizer, mode=DatasetMode.TEST)
    eval_loader = DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)

    acc_count = 0
    result_records = []  # <<< 修改处：用于保存所有样本结果

    for data in tqdm(eval_loader):
        fed_data = {"salient_ids": data["salient_ids"].to(device),
                    "salient_attention_mask": data["salient_attention_mask"].to(device),
                    "mask_ids": data["mask_ids"].to(device),
                    "mask_attention_mask": data["mask_attention_mask"].to(device),
                    "img": data["img"].to(device)}
        result = salient_model(**fed_data)
        logits = result.logits
        cls_prob = F.softmax(logits, dim=-1)
        cls = cls_prob.argmax(-1).detach()
        acc_count += (cls.cpu() == data["label"]).sum().item()

        # <<< 修改处：记录 sample_id 和每个类别的概率
        for i in range(cls_prob.size(0)):
            sample_id = data["sample_id"][i].item()
            probs = cls_prob[i].detach().cpu().tolist()
            pred_label = cls[i].item()  # <<< 新增：获取预测类别
            gt_label = data["label"][i].item()
            record = {"sample_id": sample_id, "label": gt_label, "pred_label": pred_label}
            for j, p in enumerate(probs):
                record[f"class_{j}_prob"] = p
            result_records.append(record)

    total_samples = len(eval_loader.dataset)
    acc = acc_count / total_samples
    print(f"Accuracy: {acc:.4f}")

    # <<< 修改处：保存为 CSV 文件
    df = pd.DataFrame(result_records)
    csv_path = f"{args.dataset}_eval.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved evaluation results to {csv_path}")


if __name__ == '__main__':
    main()
