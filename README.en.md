# SentiFact / ASCA-SA

This repository contains the code for **Salience-Guided Counterfactual Framework for Multimodal Sentiment Analysis**. The project focuses on image-text multimodal sentiment analysis (MSA) and addresses a common problem in multimodal datasets: semantic bias. In practice, frequent but weakly sentiment-related words or visual semantic descriptions may form spurious correlations with incorrect sentiment labels, which can mislead a model during prediction.

The paper proposes **SentiFact**, a counterfactual-inspired debiasing framework for MSA. It uses a **Sentiment Salience Identification Module (SSIM)** to separate sentiment-salient and sentiment-non-salient information, constructs counterfactual inputs through the **Salience-Guided Counterfactual Framework (SGCF)**, and reduces semantic bias by contrasting factual and counterfactual predictions.

## Method Overview

SentiFact contains four main components:

1. **Semantic Bias Discovery**  
   In multimodal sentiment datasets, both text tokens and image-derived semantic descriptions may contain biased cues. For example, neutral object words or scene words may appear frequently in one sentiment class, causing the model to learn shortcuts instead of true sentiment signals.

2. **SSIM: Sentiment Salience Identification**  
   SSIM estimates token-level sentiment contribution with a sentiment analysis model and gradient-based attribution. According to the threshold `mask_factor`, the input is divided into:

   - `salient_text` / `salient_clip`: sentiment-salient parts, such as sentiment words, negation cues, or key affective expressions.
   - `mask_text` / `mask_clip`: sentiment-non-salient parts, which are treated as potential bias sources for counterfactual reasoning.

3. **SGCF: Salience-Guided Counterfactual Construction**  
   For the text modality, SGCF uses the non-salient text identified by SSIM to construct counterfactual textual inputs. For the visual modality, this implementation first generates image semantic descriptions with CLIP/CoCa, then applies SSIM to those descriptions to handle visual semantic bias.

4. **Semantic Bias Removal**  
   The model computes logits for both factual and counterfactual inputs, then obtains the final prediction by:

   ```text
   logits_final = logits_biased - lambda * logits_counterfactual
   ```

   In this codebase, `lambda` is controlled by `negative_weight`. The default value is `0.3`.

## Current Implementation

The current code implements a SentiFact training and evaluation pipeline based on Hugging Face `Trainer`. It mainly supports MVSA-Single and MVSA-Multiple.

```text
.
|-- config.py                  # Global configuration: data paths, training options, model options, prompt templates
|-- train.py                   # Training entry point based on transformers.Trainer
|-- eval.py                    # Evaluation entry point, outputs accuracy and per-sample prediction probabilities
|-- turn.sh                    # Example script for negative_weight/lambda ablation
|-- seed_test.sh               # Example script for random-seed experiments
|-- dataset/
|   |-- base_dataset.py        # Preprocessing, CLIP caption generation, SSIM partitioning, prompt assembly
|   |-- mvsas.py               # MVSA-Single dataset wrapper
|   |-- mvsam.py               # MVSA-Multiple dataset wrapper
|   |-- tools.py               # Dataset split index reader
|   |-- mvsas/                 # MVSA-S split files and preprocessing cache
|   `-- mvsam/                 # MVSA-M split files and preprocessing cache
`-- model/
    |-- saliency_config.py     # SentiFact/SaliencyModel configuration
    |-- saliency_model.py      # Core model with factual/counterfactual logits fusion
    `-- visual_encoder.py      # ResNet visual encoder that maps images to token embeddings
```

## Environment Setup

Python 3.9+ is recommended. Install PyTorch according to your CUDA environment.

```bash
conda create -n sentifact python=3.9
conda activate sentifact

pip install torch torchvision
pip install transformers scikit-learn pandas numpy pillow tqdm
pip install open-clip-torch transformers-interpret
```

For fully offline execution, download and cache the following models in advance:

- `FacebookAI/roberta-base`
- `cardiffnlp/twitter-roberta-base-sentiment-latest`
- `coca_ViT-L-14` with `mscoco_finetuned_laion2B-s13B-b90k`
- pretrained `resnet50` weights from `torchvision`

To run offline, set `local_file_only` to `True` in `model/saliency_config.py` or `config.py`, and make sure all required model files are available in the local cache.

## Data Preparation

Default dataset paths are configured in `config.py`:

```python
self.data_path = "~/Dataset/MVSA-Single"    # MVSA-S
self.data_path = "~/Dataset/MVSA-multiple"  # MVSA-M
```

Each raw dataset directory should follow this structure:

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

MVSA-Multiple follows the same convention. The directories `dataset/mvsas/` and `dataset/mvsam/` store split indices and preprocessing caches:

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

On the first run, if samples are missing from `data.csv`, `BaseDataset` automatically fills the preprocessing cache. This includes text cleaning, image semantic description generation, and SSIM-based salient/non-salient partitioning. This process loads CLIP/CoCa and a RoBERTa sentiment model, so it may take a long time.

## Training

Train on MVSA-S:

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

Train on MVSA-M:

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

## Evaluation

After training, evaluate a saved checkpoint with:

```bash
python eval.py \
  --ckpt experiment/mvsas/best_model \
  --dataset mvsas \
  --negative_weight 0.3 \
  --batch_size 16 \
  --cuda
```

The evaluation script outputs:

- test Accuracy
- `{dataset}_eval.csv`, including `sample_id`, ground-truth label, predicted label, and class probabilities

The label mapping is defined in `config.py`:

```python
{"negative": 0, "neutral": 1, "positive": 2}
```

## Experiment Scripts

`turn.sh` scans different `negative_weight` values:

```bash
bash turn.sh
```

`seed_test.sh` runs experiments with different random seeds:

```bash
bash seed_test.sh
```

Before running these scripts, edit `dataset`, epoch number, learning rate, and output directories as needed.

## Key Parameters

| Parameter | Location | Description |
| --- | --- | --- |
| `negative_weight` | `train.py`, `eval.py` | Weight for subtracting counterfactual logits, corresponding to the debiasing weight `lambda` in the paper |
| `mask_factor` | `model/saliency_config.py` | SSIM partition ratio, corresponding to the threshold `tau` in the paper |
| `backbone_model_name` | `model/saliency_config.py` | Backbone classifier, default `FacebookAI/roberta-base` |
| `saliency_model` | `model/saliency_config.py` | Attribution model for SSIM, default `cardiffnlp/twitter-roberta-base-sentiment-latest` |
| `visual_model_name` | `model/saliency_config.py` | Visual encoder, default `resnet50` |
| `img_token_num` | `model/saliency_config.py` | Number of pseudo tokens used when inserting image features into the text sequence |
| `text_prompt`, `salient_prompt`, `mask_prompt` | `config.py` | Multimodal prompt templates |

## Paper Experiment Reference

The paper evaluates SentiFact on MVSA-S, MVSA-M, and TumEmo using ACC and Weighted-F1. In the reported setup, `mask_factor` is fixed to `0.3`, and the random seed is set to `42`. The main observations are:

- Multimodal methods generally outperform single-modal sentiment analysis methods.
- SentiFact improves robustness after counterfactual debiasing compared with its biased version.
- Different datasets may have different dominant bias sources, so textual debiasing, visual semantic debiasing, and multimodal debiasing may perform differently.
- `lambda` and `tau` should be tuned together; overly strong masking may remove true sentiment cues.

## Notes

- The first construction of `data.csv` automatically invokes models for image description generation and salience partitioning. It is recommended to verify the environment on a small subset first.
- Some Chinese comments in the source files may have encoding display issues, but the core Python logic is unaffected.
- If Hugging Face model downloads fail, check your network, proxy, or local model cache.

## Citation

If this project is helpful for your research, please cite:

```bibtex
@article{you2026sentifact,
  title = {Salience-Guided Counterfactual Framework for Multimodal Sentiment Analysis},
  author = {You, Jiali and Li, Haoran and Deng, Jiawen and Li, Wei and He, Yuanyuan and Ren, Fuji},
  journal = {Information Fusion},
  year = {2026}
}
```
