# from torch.utils.data import DataLoader
#
# from config import DatasetMode
# from dataset.mvsas import MVSAS
# from dataset.pretrain_dataset import PreTrainDataset
from torch.utils.data import DataLoader

from config import DatasetMode
from dataset.mvsas import MVSAS

dataset = MVSAS(mode=DatasetMode.TRAIN)
dataloader = DataLoader(dataset, batch_size=2, shuffle=True)
label_ids = dataset.label_ids
for i in enumerate(dataloader):
    print(i)
    pass


# dataset = PreTrainDataset()
# dataloader = DataLoader(dataset, batch_size=2, shuffle=True,num_workers=0)
# for i in enumerate(dataloader):
#     print(i)
#     pass

# from datasets import load_dataset
# from transformers import AutoTokenizer
#
# ds = load_dataset("cardiffnlp/tweet_eval", "sentiment",split="train")
# sample = ds[1]
# tokenizer = AutoTokenizer.from_pretrained('cardiffnlp/twitter-roberta-base-sentiment-latest')
# text = sample["text"]
# token_ids = tokenizer(text)
# print(sample)