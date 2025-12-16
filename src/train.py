import json
import torch
from torch.utils.data import DataLoader, Dataset, random_split
from transformers import BertTokenizerFast
from torch.optim import AdamW
from tqdm import tqdm
import os
from model import BSQAModel
from sklearn.metrics import classification_report, accuracy_score, f1_score

# config
MODEL_NAME = "bert-base-uncased"
DATA_PATH = "data/train.json"
LABEL_PATH = "data/label2id.json"
SAVE_PATH = "saved_model"
BATCH_SIZE = 4
EPOCHS = 5
LR = 3e-5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open(LABEL_PATH, 'r') as f:
    label_map = json.load(f)
NUM_LABELS = len(label_map)

class BSQADataset(Dataset):
    def __init__(self, data, tokenizer, label_map_file , max_len=128):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len

        with open(label_map_file, 'r') as f: 
            self.label2id = json.load(f)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        context = item['context']
        query = item['query']
        
        inputs = self.tokenizer(
            query,
            context,
            add_special_tokens=True,
            max_length=self.max_len,
            padding="max_length",
            truncation="only_second", 
            return_offsets_mapping=True, 
            return_tensors="pt"
        )

        input_ids = inputs["input_ids"].squeeze()
        attention_mask = inputs["attention_mask"].squeeze()
        token_type_ids = inputs["token_type_ids"].squeeze()
        offset_mapping = inputs["offset_mapping"].squeeze()

        label_text = item['type'] 
        label_id = self.label2id[label_text] 

        start_char = item['answer_start']
        end_char = item['answer_end']

        sequence_ids = inputs.sequence_ids(0)

        # Find the start and end of the context in the tokens
        token_start_index = 0
        while token_start_index < len(sequence_ids) and sequence_ids[token_start_index] != 1:
            token_start_index += 1
        
        token_end_index = len(input_ids) - 1
        while token_end_index >= 0 and sequence_ids[token_end_index] != 1:
            token_end_index -= 1

        if token_start_index >= len(sequence_ids) or token_end_index < 0:
            start_token_pos = 0
            end_token_pos = 0
        else:
            if offset_mapping[token_start_index][0] > start_char or offset_mapping[token_end_index][1] < end_char:
                start_token_pos = 0
                end_token_pos = 0
            else:
                # Move token_start_index and token_end_index to the answer
                while token_start_index < len(offset_mapping) and offset_mapping[token_start_index][0] <= start_char:
                    start_token_pos = token_start_index
                    token_start_index += 1

                while token_end_index >= 0 and offset_mapping[token_end_index][1] >= end_char:
                    end_token_pos = token_end_index
                    token_end_index -= 1

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
            "start_positions": torch.tensor(start_token_pos, dtype=torch.long),
            "end_positions": torch.tensor(end_token_pos, dtype=torch.long),
            "labels": torch.tensor(label_id, dtype=torch.long),
            "query_text": query
        }

def main():
    print(f"Starting training on {DEVICE}")
    
    # Load Data
    with open(DATA_PATH, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
    
    # Initialize Tokenizer & Model
    tokenizer = BertTokenizerFast.from_pretrained(MODEL_NAME)
    
    # Pass correct num_labels
    model = BSQAModel.from_pretrained(MODEL_NAME, num_labels=NUM_LABELS)
    model.to(DEVICE)

    # Prepare DataLoader
    dataset = BSQADataset(raw_data, tokenizer, LABEL_PATH)
    train_size = int(0.8*len(dataset))
    val_size = int(0.1*len(dataset))
    test_size = len(dataset)-train_size-val_size

    train_dataset, val_dataset, test_dataset = random_split(dataset = dataset,lengths= [train_size,val_size,test_size])

    print(f"Dataset split: Train- {len(train_dataset)}, Validation- {len(val_dataset)}, Test- {len(test_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset,batch_size = BATCH_SIZE, shuffle = False)
    test_loader = DataLoader(test_dataset,batch_size= BATCH_SIZE, shuffle= False)

    # Optimizer
    optimizer = AdamW(model.parameters(), lr=LR)

    # Training Loop
    min_val_loss = float('inf')
    model.train()
    for epoch in range(EPOCHS):
        train_loop = tqdm(train_loader, leave=True)
        total_train_loss = 0
        
        for batch in train_loop:
            # Move batch to GPU
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            token_type_ids = batch['token_type_ids'].to(DEVICE)
            start_positions = batch['start_positions'].to(DEVICE)
            end_positions = batch['end_positions'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)

            optimizer.zero_grad()
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                start_positions=start_positions,
                end_positions=end_positions,
                labels=labels
            )

            loss = outputs['loss']
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()
            train_loop.set_description(f"Epoch {epoch+1}")
            train_loop.set_postfix(loss=loss.item())
        
        model.eval()
        total_val_loss = 0
        print(f"Validation for epoch {epoch+1}")

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(DEVICE)
                attention_mask = batch['attention_mask'].to(DEVICE)
                token_type_ids = batch['token_type_ids'].to(DEVICE)
                start_positions = batch['start_positions'].to(DEVICE)
                end_positions = batch['end_positions'].to(DEVICE)
                labels = batch['labels'].to(DEVICE)

                outputs = model(
                    input_ids = input_ids,
                    attention_mask = attention_mask,
                    token_type_ids = token_type_ids,
                    start_positions = start_positions,
                    end_positions = end_positions,
                    labels = labels
                )

                total_val_loss += outputs['loss'].item()
            avg_val_loss = total_val_loss/len(val_loader)

            print(f"Validation loss: {avg_val_loss}")
            print(f"Best loss: {min_val_loss}")

            if(avg_val_loss<min_val_loss):
                print(f"Avg val loss improved")
                min_val_loss = avg_val_loss

                model.save_pretrained(SAVE_PATH)
            else:
                print(f"Avg val loss did not improve")

            model.train()

    tokenizer.save_pretrained(SAVE_PATH)
    print("Training finished")

if __name__ == "__main__":
    main()