import torch
from torch.nn import CrossEntropyLoss
from transformers import AutoModelForSequenceClassification, AutoTokenizer, PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import SequenceClassifierOutput

from model.saliency_config import SaliencyConfig
from model.visual_encoder import VisualEncoder


class SaliencyModel(PreTrainedModel):
    config_class = SaliencyConfig

    def __init__(self, config: SaliencyConfig, tokenizer=None, negative_weight=None):
        super(SaliencyModel, self).__init__(config)
        self.config = config
        self.tokenizer = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(
            config.backbone_model_name)
        self.negative_weight = negative_weight if negative_weight is not None else config.negative_weight
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 用于进行评估的模型 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        self.visual_encoder = VisualEncoder(config)
        self.backbone = AutoModelForSequenceClassification.from_pretrained(config.backbone_model_name,
                                                                           num_labels=config.num_labels,
                                                                           local_files_only=config.local_file_only)
        self.hidden_size = config.hidden_size

    def forward(self, salient_ids, salient_attention_mask, mask_ids, mask_attention_mask, img=None, labels=None):
        """
                正向传播
                :param text: 输入的文本
                :param img: 输入的图像
                :param labels: 输入的标签
                :return:
                """
        embeddings = self.backbone.get_input_embeddings()
        salient_embeddings = embeddings(salient_ids)
        mask_embeddings = embeddings(mask_ids)

        image_placeholder = salient_ids == self.tokenizer.unk_token_id
        if img is not None and image_placeholder.any():
            image_embeddings = self.visual_encoder(img)
            image_embeddings = image_embeddings.view(-1, self.hidden_size)
            salient_embeddings[image_placeholder] = image_embeddings

        text_embeddings = torch.cat((salient_embeddings, mask_embeddings), dim=0)
        attention_mask = torch.cat((salient_attention_mask, mask_attention_mask), dim=0)

        output = self.backbone(inputs_embeds=text_embeddings, attention_mask=attention_mask)
        logits = output.logits

        salient_half, mask_half = torch.chunk(logits, chunks=2, dim=0)
        logits = salient_half - self.negative_weight * mask_half
        # logits = salient_half
        loss = None
        if labels is not None:
            loss_fct = CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.backbone.num_labels), labels.view(-1))
        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=output.hidden_states,
            attentions=output.attentions,
        )
