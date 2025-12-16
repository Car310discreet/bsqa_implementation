import torch
import torch.nn as nn
from transformers import BertModel, BertPreTrainedModel

class BSQAModel(BertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        
        self.bert = BertModel(config)  
        
        self.start_outputs = nn.Linear(config.hidden_size, 1)
        self.end_outputs = nn.Linear(config.hidden_size, 1)
        
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)

        self.post_init()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        start_positions=None,
        end_positions=None,
        labels=None
    ):

        outputs = self.bert(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        
        sequence_output = outputs.last_hidden_state
        pooled_output = outputs.pooler_output        

        start_logits = self.start_outputs(sequence_output).squeeze(-1)
        end_logits = self.end_outputs(sequence_output).squeeze(-1)

        class_logits = self.classifier(pooled_output)

        total_loss = None
        if start_positions is not None and end_positions is not None and labels is not None:
            loss_fct_span = nn.CrossEntropyLoss()
            loss_fct_cls = nn.CrossEntropyLoss()

            start_loss = loss_fct_span(start_logits, start_positions)
            end_loss = loss_fct_span(end_logits, end_positions)

            cls_loss = loss_fct_cls(class_logits, labels)

            total_loss = (start_loss + end_loss) / 2 + cls_loss

        return {
            "loss": total_loss,
            "start_logits": start_logits,
            "end_logits": end_logits,
            "class_logits": class_logits,
        }