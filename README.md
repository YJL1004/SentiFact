# SentiFact / ASCA-SA

本仓库是论文 **Salience-Guided Counterfactual Framework for Multimodal Sentiment Analysis** 的代码实现。项目面向图文多模态情感分析（Multimodal Sentiment Analysis, MSA），重点解决训练数据中常见的语义偏差问题：一些高频但情感贡献较弱的词或视觉语义描述，可能与错误情感类别形成伪相关，从而误导模型预测。

论文提出的 **SentiFact** 将反事实推理引入标准 MSA 框架，通过 **Sentiment Salience Identification Module (SSIM)** 识别情感显著与非显著信息，再由 **Salience-Guided Counterfactual Framework (SGCF)** 构造反事实输入，最后用事实预测与反事实预测的差分结果降低语义偏差影响。

## 方法概览
![alt text](image.png)

SentiFact 的核心流程包括四个部分：

1. **语义偏差发现**  
   在多模态情感数据中，文本词项和图像语义描述都可能出现偏置。例如某些中性对象词或场景词频繁出现在某一类情感样本中，模型容易学习到这种伪相关，而不是学习真正的情感线索。

2. **SSIM：情感显著性识别**  
   SSIM 使用情感分析模型和梯度归因方法，为输入 token 估计情感贡献度，并按阈值 `mask_factor` 将输入拆分为：

   - `salient_text` / `salient_clip`：情感显著部分，包含更关键的情感词、否定词或情绪线索。
   - `mask_text` / `mask_clip`：情感非显著部分，作为潜在偏差来源用于反事实推理。

3. **SGCF：显著性引导的反事实构造**  
   对文本模态，SGCF 使用 SSIM 得到的非显著文本构造文本反事实输入；对视觉模态，项目先用 CLIP/CoCa 生成图像语义描述，再对描述文本做显著性划分，从而处理视觉语义偏差。

4. **语义偏差移除**  
   模型同时计算事实输入 logits 和反事实输入 logits，并使用如下形式得到最终预测：

   ```text
   logits_final = logits_biased - lambda * logits_counterfactual
   ```

   其中 `lambda` 对应代码中的 `negative_weight`，用于控制反事实偏差移除强度。当前默认值为 `0.3`。

## 当前代码实现

当前仓库实现了基于 Hugging Face `Trainer` 的 SentiFact 训练与评估流程，主要支持 MVSA-Single 和 MVSA-Multiple 数据集。

```text
.
|-- config.py                  # 全局配置：数据路径、训练参数、模型参数、prompt 模板
|-- train.py                   # 训练入口，基于 transformers.Trainer
|-- eval.py                    # 评估入口，输出准确率和逐样本预测概率 CSV
|-- turn.sh                    # negative_weight/lambda 消融实验脚本示例
|-- seed_test.sh               # 随机种子实验脚本示例
|-- dataset/
|   |-- base_dataset.py        # 数据预处理、CLIP 图像描述生成、SSIM 文本划分、prompt 组装
|   |-- mvsas.py               # MVSA-Single 数据集封装
|   |-- mvsam.py               # MVSA-Multiple 数据集封装
|   |-- tools.py               # 索引读取与文本清洗工具
|   |-- mvsas/                 # MVSA-S 预处理缓存与划分文件
|   `-- mvsam/                 # MVSA-M 预处理缓存与划分文件
|-- model/
|   |-- saliency_config.py     # SentiFact/SaliencyModel 配置
|   |-- saliency_model.py      # 事实与反事实 logits 融合的核心模型
|   |-- visual_encoder.py      # ResNet 图像编码器，将图像映射为文本 token embedding
|   |-- adapt_mask.py          # 自适应 mask 模块实验代码
|   `-- gpt_platform.py        # 可选 GPT 辅助分析接口
`-- utils/
    |-- data_collactor.py      # batch collator
    |-- data_processor.py      # processor 原型
    `-- statistics.py          # 数据统计工具
```

## 环境准备

建议使用 Python 3.9+，并根据自己的 CUDA 版本安装 PyTorch。

```bash
conda create -n sentifact python=3.9
conda activate sentifact

pip install torch torchvision
pip install transformers scikit-learn pandas numpy pillow tqdm
pip install open-clip-torch transformers-interpret spacy tiktoken num2words openai
```

如果需要完全离线运行，请提前下载并缓存以下模型：

- `FacebookAI/roberta-base`
- `cardiffnlp/twitter-roberta-base-sentiment-latest`
- `coca_ViT-L-14` with `mscoco_finetuned_laion2B-s13B-b90k`
- `torchvision` 的 `resnet50` 预训练权重

离线模式可在 `model/saliency_config.py` 或 `config.py` 中将 `local_file_only` 设为 `True`，同时确保本地缓存完整。

## 数据准备

当前代码默认数据路径在 `config.py` 中配置：

```python
self.data_path = "~/Dataset/MVSA-Single"    # MVSA-S
self.data_path = "~/Dataset/MVSA-multiple"  # MVSA-M
```

每个原始数据集目录需保持如下结构：

```text
MVSA-Single/
|-- labelResultAll.txt
`-- data/
    |-- 1.txt
    |-- 1.jpg
    |-- 2.txt
    |-- 2.jpg
    `-- ...
```

MVSA-Multiple 同理。仓库中的 `dataset/mvsas/` 和 `dataset/mvsam/` 用于保存划分索引与预处理缓存：

```text
dataset/mvsas/
|-- train_clear.json
|-- test_clear.json
`-- data.csv

dataset/mvsam/
|-- train_clear.json
|-- test_clear.json
`-- data.csv
```

首次运行时，如果 `data.csv` 中缺少样本，`BaseDataset` 会自动补齐预处理内容，包括文本清洗、图像语义描述生成、SSIM 显著/非显著划分等。该过程会加载 CLIP/CoCa、RoBERTa 情感模型，并可能耗时较长。

## 训练

训练 MVSA-S：

```bash
python train.py \
  --dataset mvsas \
  --negative_weight 0.3 \
  --num_train_epochs 25 \
  --learning_rate 1e-5 \
  --warmup_steps 100 \
  --lr_scheduler_patient 5 \
  --lr_scheduler_factor 0.1 \
  --output_dir experiment/mvsas/checkpoint \
  --logging_dir experiment/mvsas/log \
  --best_model_file experiment/mvsas/best_model
```

训练 MVSA-M：

```bash
python train.py \
  --dataset mvsam \
  --negative_weight 0.3 \
  --num_train_epochs 25 \
  --learning_rate 1e-5 \
  --warmup_steps 100 \
  --output_dir experiment/mvsam/checkpoint \
  --logging_dir experiment/mvsam/log \
  --best_model_file experiment/mvsam/best_model
```

`train.py` 目前参数列表中包含 `tw17` 选项，但数据集实例化逻辑当前只实现了 `mvsas` 和 `mvsam`。如需支持 Twitter 或 TumEmo，需要补充对应的 Dataset 类与配置。

## 评估

训练完成后，可以使用保存的 checkpoint 进行评估：

```bash
python eval.py \
  --ckpt experiment/mvsas/best_model \
  --dataset mvsas \
  --negative_weight 0.3 \
  --batch_size 16 \
  --cuda
```

评估脚本会输出：

- 测试集 Accuracy
- `{dataset}_eval.csv`，包含 `sample_id`、真实标签、预测标签以及每个类别概率

类别映射见 `config.py`：

```python
{"negative": 0, "neutral": 1, "positive": 2}
```

## 实验脚本

`turn.sh` 用于扫描不同 `negative_weight`：

```bash
bash turn.sh
```

`seed_test.sh` 用于不同随机种子实验：

```bash
bash seed_test.sh
```

运行前可按需要修改脚本中的 `dataset`、epoch、学习率、输出目录等参数。

## 关键参数

| 参数 | 位置 | 说明 |
| --- | --- | --- |
| `negative_weight` | `train.py`, `eval.py` | 反事实 logits 的扣减权重，对应论文中的 debiasing weight `lambda` |
| `mask_factor` | `model/saliency_config.py` | SSIM 显著性划分比例，对应论文中的阈值 `tau` |
| `backbone_model_name` | `model/saliency_config.py` | 最终分类骨干，默认 `FacebookAI/roberta-base` |
| `saliency_model` | `model/saliency_config.py` | SSIM 归因模型，默认 `cardiffnlp/twitter-roberta-base-sentiment-latest` |
| `visual_model_name` | `model/saliency_config.py` | 图像编码器，默认 `resnet50` |
| `img_token_num` | `model/saliency_config.py` | 图像特征插入文本序列时使用的伪 token 数量 |
| `text_prompt`, `salient_prompt`, `mask_prompt` | `config.py` | 多模态 prompt 模板 |

## 论文实验设置参考

论文在 MVSA-S、MVSA-M 和 TumEmo 上验证了 SentiFact，并使用 ACC 和 Weighted-F1 作为指标。论文中 `mask_factor` 默认固定为 `0.3`，随机种子设为 `42`。主要结论包括：

- 多模态方法整体优于单模态情感分析。
- 加入反事实去偏后，SentiFact 相比 biased 版本整体更稳健。
- 不同数据集的偏差来源不同，文本去偏、视觉语义去偏和多模态去偏的最佳效果可能不同。
- `lambda` 和 `tau` 需要配合调节；过强 mask 可能误删真正的情感线索。

## 注意事项

- 首次构建 `data.csv` 时会自动调用模型生成图像描述和显著性划分，建议先在小规模样本上确认环境可用。
- 代码中部分中文注释可能存在编码显示问题，但不影响核心 Python 逻辑。
- 如果遇到 Hugging Face 模型下载失败，请先确认网络、代理或本地缓存路径。

## Citation

如果本项目对你的研究有帮助，请引用论文：

```bibtex
@article{you2026salience,
  title={Salience-Guided Counterfactual Framework for Multimodal Sentiment Analysis},
  author={You, Jiali and Li, Haoran and Deng, Jiawen and Li, Wei and He, Yuanyuan and Ren, Fuji},
  journal={Information Fusion},
  pages={104587},
  year={2026},
  publisher={Elsevier}
}
```
