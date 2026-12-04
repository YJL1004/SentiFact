import csv
import os
import re
from abc import abstractmethod
from string import Template
from typing import List

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, \
    PreTrainedTokenizer
from transformers_interpret.explainers.text import SequenceClassificationExplainer

from config import config


class BaseDataset(Dataset):
    def __init__(self, processed_dir: str, tokenizer: PreTrainedTokenizer):
        super(BaseDataset, self).__init__()
        # 获得样本列表
        self.ids = self.__getids__()
        if not os.path.exists(processed_dir):
            os.makedirs(processed_dir)
        self.local_only = config.salient_config.local_file_only
        self.processed_path = os.path.join(processed_dir, "data.csv")
        self.unique_labels = self.__get_unique_labels__()
        self.processed_data = self.get_processed_data()
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 接下来是获得IDS要用的东西 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        self.img_token_num = config.salient_config.img_token_num
        try:
            self.tokenizer = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(
                config.salient_config.backbone_model_name, local_file_only=self.local_only)
            self.tokenizer.add_special_tokens(
                {"cls_token": '<s>', 'unk_token': '<unk>', 'sep_token': '</s>', 'pad_token': '<pad>',
                 'mask_token': '<mask>'})
        except Exception as e:
            print(f"在构建Basedataset的tokenizer发生错误：{e}")
        self.max_input_len = config.salient_config.max_input_len
        text_prompt = config.salient_config.text_prompt
        salient_prompt = config.salient_config.salient_prompt
        mask_prompt = config.salient_config.mask_prompt
        self.text_prompt_template = Template(text_prompt)
        self.salient_prompt_template = Template(salient_prompt)
        self.mask_prompt_template = Template(mask_prompt)

    @property
    def label_num(self) -> int:
        return len(self.unique_labels)

    @property
    def label_ids(self):
        label_ids = []
        for label in self.unique_labels:
            idx = self.tokenizer(label, return_tensors="pt", add_special_tokens=False)["input_ids"][0].item()
            label_ids.append(idx)
        return label_ids

    @abstractmethod
    def __get_unique_labels__(self) -> List[str]:
        raise NotImplementedError

    @abstractmethod
    def __getids__(self) -> List[int]:
        raise NotImplementedError

    @abstractmethod
    def __getimage__(self, idx: int) -> Image:
        raise NotImplementedError

    @abstractmethod
    def __get_label__(self, idx: int) -> int:
        """
        获得label，注意这里的label务必为文本，分类任务会自动进行处理，不能是index
        :param idx:
        :return:
        """
        raise NotImplementedError

    def __get_label_txt__(self, idx: int) -> str:
        raise NotImplementedError

    @abstractmethod
    def __gettext__(self, idx: int) -> str:
        raise NotImplementedError

    @abstractmethod
    def __getaspect__(self, idx: int) -> str:
        raise NotImplementedError

    def get_processed_data(self):
        """
        获得经过处理的数据
        :return: 经过处理的数据
        """
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 没有文件则创建文件 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        if not os.path.exists(self.processed_path):
            with open(self.processed_path, mode='w', newline='') as file:
                writer = csv.writer(file)
                # 保留旧缓存的列结构，便于继续向已有 data.csv 追加样本。
                writer.writerow(
                    ["idx", "label", "label_txt", "clip_txt", "text", "salient_text", "mask_text", "salient_clip",
                     "mask_clip", "aspect", "main_subject_output", "relationship_output", "sentiment_output"])
        data = pd.read_csv(self.processed_path, encoding='utf-8', index_col=False, na_filter=False)
        data = np.array(data.values.tolist())
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 检查数据的完整性 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        if not self.check_and_fix_data(data):
            data = pd.read_csv(self.processed_path, encoding='utf-8')
            data = np.array(data.values.tolist())
        data = data[np.isin(data[:, 0].astype(int), self.ids)]
        return data

    def check_and_fix_data(self, data: np.ndarray):
        """
        检查和修复数据（只处理缺失的样本）
        :param data: 刚刚读取的数据
        :return: 检查通过True，否则False
        """
        try:
            current_ids = set(data[:, 0].astype(int))
            missing_ids = list(set(self.ids) - current_ids)
        except:
            missing_ids = self.ids
        if len(missing_ids) > 0:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 初始化CLIP模型 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            clip_model, _, clip_transform = open_clip.create_model_and_transforms(
                model_name="coca_ViT-L-14",
                pretrained="mscoco_finetuned_laion2B-s13B-b90k",
                device=device
            )
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 初始化显著性模型 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            salicency_model = AutoModelForSequenceClassification.from_pretrained(config.salient_config.saliency_model,
                                                                                 local_files_only=self.local_only).to(
                device)
            salicency_tokenizer = AutoTokenizer.from_pretrained(config.salient_config.saliency_model,
                                                                local_files_only=self.local_only)
            mask_factor = config.salient_config.mask_factor
            cls_explainer = SequenceClassificationExplainer(salicency_model, salicency_tokenizer)
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 这里开始逐个恢复缺失的数据 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            for idx in tqdm(missing_ids):
                # try:
                # ━━━━━━━━━━━━━━━━━━━━━━━━━━━ 标签、图像、文本处理 ━━━━━━━━━━━━━━━━━━━━━━━━━━━
                label = self.__get_label__(idx)
                label_txt = self.__get_label_txt__(idx)
                img = self.__getimage__(idx)
                text = self.__gettext__(idx)
                aspect = self.__getaspect__(idx)
                # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 生成CLIP ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                with torch.no_grad(), torch.amp.autocast('cuda'):
                    img = clip_transform(img).unsqueeze(0).to(device)
                    generated = clip_model.generate(img)
                    clip_txt = open_clip.decode(generated[0]).split("<end_of_text>")[0].replace("<start_of_text>",
                                                                                                "")
                    # 在标点符号前后规范化空格
                    clip_txt = re.sub(r'\s([?.!,:])', r'\1', clip_txt)  # 删除标点符号前的空格
                    clip_txt = re.sub(r'([?.!,:])\s', r'\1 ', clip_txt)  # 确保标点符号后有空格
                    clip_txt = clip_txt.strip()
                # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 词性显著性部分 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                if text != '':
                    word_attributions = cls_explainer(text)
                    del word_attributions[0]  # 删除第一个元素
                    del word_attributions[-1]  # 删除最后一个元素
                    sorted_attributions = sorted(word_attributions, key=lambda x: -x[1])
                    attribution_truncate = int(len(sorted_attributions) * (1 - mask_factor))
                    truncate_score = sorted_attributions[attribution_truncate][1]
                    salient_text = ' '.join(word for word, weight in word_attributions if weight >= truncate_score)
                    mask_text = ' '.join(word for word, weight in word_attributions if weight < truncate_score)
                else:
                    salient_text = ''
                    mask_text = ''
                # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━ clip显著性部分 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                if clip_txt != '':
                    clip_attributions = cls_explainer(clip_txt)
                    del clip_attributions[0]  # 删除第一个元素
                    del clip_attributions[-1]  # 删除最后一个元素
                    sorted_clip_attributions = sorted(clip_attributions, key=lambda x: -x[1])
                    clip_attribution_truncate = int(len(sorted_clip_attributions) * (1 - mask_factor))
                    truncate_score = sorted_clip_attributions[clip_attribution_truncate][1]
                    salient_clip = ' '.join(word for word, weight in clip_attributions if weight >= truncate_score)
                    mask_clip = ' '.join(word for word, weight in clip_attributions if weight < truncate_score)
                else:
                    salient_clip = ''
                    mask_clip = ''
                data_piece = [idx, label, label_txt, clip_txt, text, salient_text, mask_text, salient_clip, mask_clip,
                              aspect, "", "", ""]
                with open(self.processed_path, mode='a+', newline='', encoding='utf-8') as file:
                    writer = csv.writer(file)
                    writer.writerow(data_piece)
            # except Exception as e:
            #     print(f"{type(e).__name__}: {e}")
            return False
        else:
            return True

    def __len__(self):
        return len(self.processed_data)

    def prompt_assembler(self, data):
        """
        根据Model Type组装所需要的prompt和对应的label
        :param data: 数据对象
        :return: Dict
        """
        _, label, label_txt, clip_txt, text, salient_text, mask_text, salient_clip, mask_clip, aspect = data[:10]
        img_holder = "<unk>" * self.img_token_num
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 对应生成模型的PROMPT ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        mapping = {'text': text, 'clip_txt': clip_txt, 'img_holder': img_holder, 'label': label, 'label_txt': label_txt,
                   "salient_text": salient_text, "mask_text": mask_text,
                   "salient_clip": salient_clip, "mask_clip": mask_clip, 'aspect': aspect}
        text_prompt = self.text_prompt_template.safe_substitute(mapping)
        salient_prompt = self.salient_prompt_template.safe_substitute(mapping)
        mask_prompt = self.mask_prompt_template.safe_substitute(mapping)
        return text_prompt, salient_prompt, mask_prompt

    def get_input_ids_attention_mask(self, text):
        tokenizer_output = self.tokenizer(text, max_length=self.max_input_len, padding='max_length',
                                          add_special_tokens=False, return_tensors='pt')
        return tokenizer_output['input_ids'].squeeze(0), tokenizer_output['attention_mask'].squeeze(0)

    def __getitem__(self, idx):
        data = self.processed_data[idx]
        sample_id = int(data[0])
        label = int(data[1])
        label_txt = data[2]
        img = self.__getimage__(sample_id)
        img = transforms.Resize(config.salient_config.img_shape)(img)
        img = transforms.ToTensor()(img)
        text_prompt, salient_prompt, mask_prompt = self.prompt_assembler(data)
        text_ids, text_attention_mask = self.get_input_ids_attention_mask(text_prompt)
        salient_ids, salient_attention_mask = self.get_input_ids_attention_mask(salient_prompt)
        mask_ids, mask_attention_mask = self.get_input_ids_attention_mask(mask_prompt)
        return_dict = {"sample_id": sample_id, "label": label, "label_txt": label_txt, "text_prompt": text_prompt,
                       "text_ids": text_ids, "text_attention_mask": text_attention_mask,
                       "salient_prompt": salient_prompt, "salient_ids": salient_ids,
                       "salient_attention_mask": salient_attention_mask, "mask_prompt": mask_prompt,
                       "mask_ids": mask_ids, "mask_attention_mask": mask_attention_mask, "img": img}
        return return_dict
