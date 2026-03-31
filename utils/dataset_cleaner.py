import json
import os

def clean_and_reset_conversation_ids(input_filepath: str, output_filepath: str):
    """
    Reads a JSONL file, filters out conversations with empty utterances,
    resets the 'id' of the remaining conversations to their 0-indexed line number,
    and writes the cleaned and re-indexed data to a new JSONL file.

    Args:
        input_filepath (str): The path to the input JSONL file.
        output_filepath (str): The path to the output JSONL file with cleaned and reset IDs.
    """
    if not os.path.exists(input_filepath):
        print(f"Error: Input file not found - {input_filepath}")
        return

    print(f"Cleaning (removing empty utterances) and resetting conversation IDs in '{input_filepath}' and saving to '{output_filepath}'...")
    
    removed_count = 0
    cleaned_id_counter = 0

    try:
        with open(input_filepath, 'r', encoding='utf-8') as infile, \
             open(output_filepath, 'w', encoding='utf-8') as outfile:
            
            for i, line in enumerate(infile):
                try:
                    data = json.loads(line)
                    conversation_turns = data.get('conversation', [])
                    
                    has_empty_utterance = False
                    for turn in conversation_turns:
                        if turn.get('text') == "":
                            has_empty_utterance = True
                            break
                    
                    if has_empty_utterance:
                        removed_count += 1
                        # print(f"  Skipping conversation {data.get('id', 'N/A')} at original line {i} due to empty utterance.")
                        continue # Skip writing this conversation
                    
                    data['id'] = cleaned_id_counter  # Reset ID to a sequential counter for kept conversations
                    outfile.write(json.dumps(data) + '\n')
                    cleaned_id_counter += 1

                except json.JSONDecodeError:
                    print(f"  Warning: Skipping invalid JSON line at original line {i} in {input_filepath}: {line.strip()}")
                except KeyError:
                    print(f"  Warning: Skipping line {i} in {input_filepath} as it does not have a 'conversation' field.")
        
        print(f"Successfully cleaned and reset IDs. {removed_count} conversations removed due to empty utterances.")
        print(f"Total conversations remaining: {cleaned_id_counter}")
        print(f"Cleaned data saved to '{output_filepath}'.")

    except Exception as e:
        print(f"An error occurred during cleaning and ID reset: {e}")

def count_empty_utterances(input_filepath: str):
    """
    Counts the number of conversations in a JSONL file where one or more
    utterances (text field in the conversation list) are empty quotation marks ("").

    Args:
        input_filepath (str): The path to the input JSONL file.
    """
    if not os.path.exists(input_filepath):
        print(f"Error: Input file not found - {input_filepath}")
        return

    print(f"Counting conversations with empty utterances in '{input_filepath}'...")
    
    conversations_with_empty_utterances = 0
    total_conversations = 0

    try:
        with open(input_filepath, 'r', encoding='utf-8') as infile:
            for i, line in enumerate(infile):
                total_conversations += 1
                try:
                    data = json.loads(line)
                    conversation_turns = data.get('conversation', [])
                    
                    found_empty = False
                    for turn in conversation_turns:
                        if turn.get('text') == "":
                            found_empty = True
                            break
                    
                    if found_empty:
                        conversations_with_empty_utterances += 1
                except json.JSONDecodeError:
                    print(f"  Warning: Skipping invalid JSON line at line {i} in {input_filepath}: {line.strip()}")
                except KeyError:
                    print(f"  Warning: Skipping line {i} in {input_filepath} as it does not have a 'conversation' field.")
        
        print(f"Total conversations processed: {total_conversations}")
        print(f"Number of conversations with one or more empty utterances (\"\"): {conversations_with_empty_utterances}")

    except Exception as e:
        print(f"An error occurred during empty utterance count: {e}")

if __name__ == '__main__':
    OUTPUTS_DIR = 'outputs'
    DEFAULT_INPUT_FILE = os.path.join(OUTPUTS_DIR, "combined_empathy_dataset.jsonl")
    CLEANED_OUTPUT_FILE = os.path.join(OUTPUTS_DIR, "combined_empathy_dataset_cleaned.jsonl")

    print("--- Running Dataset Cleaner ---")

    # --- Clean and Reset Conversation IDs ---
    clean_and_reset_conversation_ids(DEFAULT_INPUT_FILE, CLEANED_OUTPUT_FILE)

    print("\n--- Counting Empty Utterances in Cleaned File ---")
    # Count empty utterances in the newly cleaned file
    count_empty_utterances(CLEANED_OUTPUT_FILE)
