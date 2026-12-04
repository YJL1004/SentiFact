from transformers import AutoModelForSequenceClassification, AutoTokenizer

model_name = "distilbert-base-uncased-finetuned-sst-2-english"
model = AutoModelForSequenceClassification.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# With both the model and tokenizer initialized we are now able to get explanations on an example text.

from transformers_interpret import SequenceClassificationExplainer

cls_explainer = SequenceClassificationExplainer(
    model,
    tokenizer)
word_attributions = cls_explainer("A group of people in uniform sitting at a table")
cls_explainer.visualize("distilbert_negative.html")
del word_attributions[0]      # 删除第一个元素
del word_attributions[-1]     # 删除最后一个元素
sorted_attributions = sorted(word_attributions, key=lambda x: -x[1])
attribution_truncate = int(len(sorted_attributions)*0.7)
truncate_score = sorted_attributions[attribution_truncate][1]
salient_text = ' '.join(word for word, weight in word_attributions if weight >= truncate_score)
mask_text = ' '.join(word for word, weight in word_attributions if weight < truncate_score)
pass
