import json

def generate_label_map(train_file, map_file):
    with open(train_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    unique_labels = set()
    for item in data:
        if "type" in item:
            unique_labels.add(item["type"])
    
    label2id = {label: i for i, label in enumerate(sorted(unique_labels))}
    
    with open(map_file, 'w', encoding='utf-8') as f:
        json.dump(label2id, f, indent=2)
        
    print(f"Found {len(label2id)} unique labels.")
    print(f"Saved mapping to {map_file}")

if __name__ == "__main__":
    generate_label_map("data/train.json", "data/label2id.json")