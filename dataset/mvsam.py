import os
import re
from typing import List

from PIL import Image

from config import config, DatasetMode
from dataset.base_dataset import BaseDataset
from dataset.tools import read_index


class MVSAM(BaseDataset):
    def __init__(self, root=None, tokenizer=None, mode=DatasetMode.TRAIN):
        root = root if root is not None else config.mvsam.data_path
        self.processed_dir = config.mvsam.processed_dir
        self.label_id_mapping = config.mvsam.label_id_mapping
        self.root = os.path.expanduser(root)
        self.label_filepath = os.path.join(self.root, 'labelResultAll.txt')
        self.raw_data_filepath = os.path.join(self.root, 'data')
        self.label_mapping = self.get_label()
        self.unique_labels = list(set(self.label_mapping.values()))
        self.mode = mode
        super(MVSAM, self).__init__(self.processed_dir,tokenizer)


    def get_label(self):
        with open(self.label_filepath, 'r') as f:
            lines = f.readlines()
            lines.pop(0)  # 第一条是label
            count0 = 0
            count1 = 0
            label_mapping = {}
            for l in lines:
                id, senti1, senti2, senti3 = l.split()
                t1, i1 = senti1.split(',')
                t2, i2 = senti2.split(',')
                t3, i3 = senti3.split(',')

                def f(a, b, c):
                    d = {'negative': 0, 'neutral': 0, 'positive': 0}
                    d[a] += 1
                    d[b] += 1
                    d[c] += 1
                    if d["negative"] and d["positive"]:
                        return None
                    for i in d.keys():
                        if d[i] == 2 or d[i] == 3:
                            return i
                    # print(a, b, c)
                    return None

                t_senti = f(t1, t2, t3)
                i_senti = f(i1, i2, i3)
                if t_senti is None or i_senti is None:
                    count0 += 1
                    continue

                if (t_senti == 'positive' and i_senti == 'negative') or (
                        i_senti == 'positive' and t_senti == 'negative'):
                    count1 += 1  # conflict
                elif t_senti == i_senti:
                    label_mapping[int(id)] = t_senti
                elif t_senti == 'neutral' and i_senti == 'negative':
                    label_mapping[int(id)] = i_senti
                elif i_senti == 'neutral' and t_senti == 'negative':
                    label_mapping[int(id)] = t_senti
                else:
                    continue
        return label_mapping

    def __getids__(self) -> List[int]:
        if self.mode ==  DatasetMode.TRAIN:
            ids = read_index(config.mvsam.train_index_file, dtype=int)
        elif self.mode == DatasetMode.TEST:
            ids = read_index(config.mvsam.test_index_file, dtype=int)
        else:
            raise ValueError('没有index文件可供读取')
        return ids

    def __gettext__(self, idx: int) -> str:
        with open(os.path.join(self.raw_data_filepath, f"{idx}.txt"), 'r',
                  encoding='unicode_escape') as data_file:
            text = data_file.read()
            url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
            hashtag_pattern = r'#\S+'
            username_pattern = r'\S*@\S+'
            # 去除 URL 和表情符号
            text_without_urls = re.sub(url_pattern, '', text)
            text_without_username = re.sub(username_pattern, '', text_without_urls)
            text_cleaned = re.sub(hashtag_pattern, '', text_without_username)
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
