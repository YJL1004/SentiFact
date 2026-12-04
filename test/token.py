import torch
from transformers import AutoTokenizer

# 选择一个预训练的模型作为 tokenizer
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased",local_files_only=True)

# 输入文本
text = ["I love programming with Python","The first sequence to be encoded."]

# 将文本分词为 token
tokens = tokenizer(text,padding=True,truncation=True,return_tensors="pt",add_special_tokens=False)

weight = 0.8 * torch.rand_like(tokens["input_ids"].float()) + 0.2

padding_id = tokenizer.pad_token_id
masked_ids = torch.where(weight >= 0.5, tokens["input_ids"], torch.full_like(tokens["input_ids"], padding_id))

resume = tokenizer.batch_decode(tokens["input_ids"],skip_special_tokens=True)
resume2 = tokenizer.batch_decode(masked_ids,skip_special_tokens=True)

pass
