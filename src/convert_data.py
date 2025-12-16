import json
import os
import glob
from tqdm import tqdm

INPUT_DIR = "data/CASIE/data/annotation"
OUTPUT_FILE = "data/train.json"

Q_TRIGGER_NR = "What is the trigger of the event?"

Q_ARG_NR = "What is the argument of the event?"

Q_FORWARD = "What is the event argument corresponding to {type} type event driven by trigger {trigger}?"

Q_BACKWARD = "What is the event trigger corresponding to argument {argument}?"

def convert(filepath):
    extracted_data = []

    try:
        with open(filepath,'r') as f:
            file = json.load(f)
    except Exception as e:
        print(f"Error while loading file {filepath}: {e}")
        return []
    

    context = file.get('content','')
    if not context:
        return []
    
    cyberevent = file.get('cyberevent',{})
    if not cyberevent:
        return []
    
    hoppers = cyberevent.get('hopper',[])

    for hopper in hoppers:
        events = hopper.get('events',[])

        for event in events:

            trigger = event.get('nugget',{})
            trigger_text = trigger.get('text')
            trigger_start = trigger.get('startOffset')
            trigger_end = trigger.get('endOffset')
            event_type = event.get('subtype','Event')

            if not trigger_text:
                continue

            extracted_data.append({
                "context": context,
                "query": Q_TRIGGER_NR,
                "answer_text": trigger_text,
                "answer_start": trigger_start,
                "answer_end": trigger_end,
                "type": event_type
            })

            arguments = event.get('argument',[])

            for argument in arguments:
                arg_text = argument.get('text')
                arg_start = argument.get('startOffset')
                arg_end = argument.get('endOffset')
                arg_role = argument.get('role',{}).get('type','Argument')

                if not arg_text:
                    continue

                extracted_data.append({
                    "context": arg_text,
                    "query": Q_ARG_NR,
                    "answer_start": arg_start,
                    "answer_end": arg_end,
                    "type": arg_role
                })

                q_fwd = Q_FORWARD.format(type = event_type, trigger = trigger_text)
                extracted_data.append({
                    "context": context,
                    "query": q_fwd,
                    "answer_text": arg_text,
                    "answer_start": arg_start,
                    "answer_end": arg_end,
                    "type": arg_role
                })

                q_bwd = Q_BACKWARD.format(argument = arg_text)
                extracted_data.append({
                    "context": context,
                    "query": q_bwd,
                    "answer_text": trigger_text,
                    "answer_start": trigger_start,
                    "answer_end": trigger_end,
                    "type": event_type
                })
        
        return extracted_data
    
def main():
    print(f"Starting conversion from {INPUT_DIR}")

    all_files = glob.glob(os.path.join(INPUT_DIR,"*.json"))

    print(f"Number of files: {len(all_files)}")

    train_data = []

    for filepath in tqdm(all_files):
        examples = convert(filepath = filepath)
        train_data.extend(examples)
    
    print(f"Saving training data to {OUTPUT_FILE}")

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(train_data, f, indent=2)

    print("Process Done")

if __name__ == "__main__":
    main()