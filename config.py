from enum import Enum

from model.saliency_config import SaliencyConfig


class MVSASConfig:
    def __init__(self):
        self.data_path = "~/Dataset/MVSA-Single"
        self.processed_dir = 'dataset/mvsas/'
        self.test_index_file = 'dataset/mvsas/test_clear.json'
        self.train_index_file = 'dataset/mvsas/train_clear.json'
        self.label_id_mapping = {"positive": 2, "negative": 0, "neutral": 1}


class MVSAMConfig:
    def __init__(self):
        self.data_path = "~/Dataset/MVSA-multiple"
        self.processed_dir = 'dataset/mvsam/'
        self.test_index_file = 'dataset/mvsam/test_clear.json'
        self.train_index_file = 'dataset/mvsam/train_clear.json'
        self.label_id_mapping = {"positive": 2, "negative": 0, "neutral": 1}


class DatasetMode(Enum):
    TRAIN = 1
    TEST = 2


class Config:
    def __init__(self):
        self.mvsas = MVSASConfig()
        self.mvsam = MVSAMConfig()
        self.salient_config = SaliencyConfig(text_prompt="<s>$text, $clip_txt, $img_holder</s>",
                                             salient_prompt="<s>$text, $clip_txt, $img_holder</s>",
                                             # mask_prompt="<s>$mask_text, $mask_clip</s>",
                                             # mask_prompt="<s>$mask_text</s>",
                                             mask_prompt="<s>$mask_clip</s>",
                                             negative_weight=0.3)


config = Config()
