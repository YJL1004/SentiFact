import os
import re
from typing import List

from PIL import Image

from config import config, DatasetMode
from dataset.base_dataset import BaseDataset
from dataset.tools import read_index


class MVSAS(BaseDataset):
    def __init__(self, root=None,tokenizer=None, mode=DatasetMode.TRAIN):
        root = root if root is not None else config.mvsas.data_path
        self.processed_dir = config.mvsas.processed_dir
        self.label_id_mapping = config.mvsas.label_id_mapping
        self.root = os.path.expanduser(root)
        self.label_filepath = os.path.join(self.root, 'labelResultAll.txt')
        self.raw_data_filepath = os.path.join(self.root, 'data')
        self.label_mapping = self.get_label()
        self.unique_labels = list(set(self.label_mapping.values()))
        self.mode = mode
        super(MVSAS, self).__init__(self.processed_dir,tokenizer)

    def get_label(self):
        with open(self.label_filepath, 'r') as f:
            lines = f.readlines()
            lines.pop(0)  # 第一条是label
            label_mapping = {}
            for line in lines:
                id, assigns = line.split()
                label1, label2 = assigns.split(',')
                labels = [re.sub(r'[^a-zA-Z]', '', s) for s in [label1, label2]]
                id = int(id)
                # ────────────────────────── 获得一个统一的label ──────────────────────────
                if 'positive' in labels and 'negative' in labels:
                    continue  # 发现冲突label，直接跳过该label
                positive_count = labels.count('positive')
                negative_count = labels.count('negative')
                neutral_count = labels.count('neutral')
                half_num = len(labels) // 2
                label = None
                if positive_count >= half_num:
                    label = "positive"
                elif negative_count >= half_num:
                    label = "negative"
                elif neutral_count >= half_num:
                    label = "neutral"
                if label is None:
                    continue
                label_mapping[id] = label
        return label_mapping

    def __getids__(self) -> List[int]:
        if self.mode == DatasetMode.TRAIN:
            ids = read_index(config.mvsas.train_index_file, dtype=int)
        elif self.mode == DatasetMode.TEST:
            ids = read_index(config.mvsas.test_index_file, dtype=int)
        else:
            raise ValueError('没有index文件可供读取')
        return ids

    def __gettext__(self, idx: int) -> str:
        with open(os.path.join(self.raw_data_filepath, f"{idx}.txt"), 'r',
                  encoding='unicode_escape') as data_file:
            text = data_file.read()
            url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
            hashtag_pattern = r'(?<!\S)#(\w+)'
            username_pattern = r'\S*@\S+'
            # 去除 URL 和表情符号
            text_without_urls = re.sub(url_pattern, '', text)
            text_without_username = re.sub(username_pattern, '', text_without_urls)
            text_cleaned = re.sub(hashtag_pattern, r'\1', text_without_username)
            # 移除多余的空格
            text_cleaned = re.sub(r'\s+', ' ', text_cleaned).strip()
        return text_cleaned

    def __get_label__(self, idx: int) -> int:
        return self.label_id_mapping[self.label_mapping[idx]]

    def __get_label_txt__(self, idx: int) -> str:
        return self.label_mapping[idx]

    def __getimage__(self, idx: int) -> Image:
        img_path = os.path.join(self.raw_data_filepath, f"{idx}.jpg")
        img = Image.open(img_path).convert("RGB")
        return img

    def __get_unique_labels__(self) -> List[str]:
        return self.unique_labels

    def __getaspect__(self, idx: int) -> str:
        return ""
