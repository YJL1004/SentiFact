from transformers import PretrainedConfig


class SaliencyConfig(PretrainedConfig):
    model_type = "saliency_model"

    # Placeholder:  $text 原始文本,  $clip_txt clip输出, $img_holder 图像嵌入, $label 标签id, $label_txt 标签文本
    #               $salient_text 显著文本, $mask_text 非显著文本,$salient_clip 显著clip, $mask_clip 非显著clip, $aspect 方面词

    def __init__(self, backbone_model_name="FacebookAI/roberta-base",
                 saliency_model="cardiffnlp/twitter-roberta-base-sentiment-latest",
                 mask_factor=0.3,
                 negative_weight=0.3,
                 visual_model_name="resnet50",
                 max_input_len=512,
                 hidden_size=768,
                 img_shape=(224, 224),
                 img_token_num=5,
                 num_labels=3,
                 text_prompt="<s>$text, $clip_txt, $img_holder</s>",
                 salient_prompt="<s>$text, $clip_txt, $img_holder</s>",
                 mask_prompt="<s>$mask_text</s>",
                 local_file_only=False, **kwargs):
        super().__init__(**kwargs)
        self.backbone_model_name = backbone_model_name
        self.saliency_model = saliency_model
        self.mask_factor = mask_factor
        self.negative_weight = negative_weight
        self.visual_model_name = visual_model_name
        self.max_input_len = max_input_len
        self.hidden_size = hidden_size
        self.img_shape = img_shape
        self.img_token_num = img_token_num
        self.num_labels = num_labels
        self.local_file_only = local_file_only
        self.text_prompt = text_prompt
        self.mask_prompt = mask_prompt
        self.salient_prompt = salient_prompt
