import json
import os

def combine_jsonl_files(input_filepaths: list, output_filepath: str):
    """
    Combines multiple JSONL files into a single JSONL file.

    Args:
        input_filepaths (list): A list of paths to the input JSONL files.
        output_filepath (str): The path for the combined output JSONL file.
    """
    if not input_filepaths:
        print("No input files provided to combine.")
        return

    print(f"Combining {len(input_filepaths)} JSONL files into {output_filepath}...")

    try:
        with open(output_filepath, 'w', encoding='utf-8') as outfile:
            for i, in_path in enumerate(input_filepaths):
                print(f"  Processing file {i+1}/{len(input_filepaths)}: {in_path}")
                try:
                    with open(in_path, 'r', encoding='utf-8') as infile:
                        for line in infile:
                            # Basic validation: ensure it's valid JSON before writing
                            try:
                                json_obj = json.loads(line)
                                outfile.write(json.dumps(json_obj) + '\n')
                            except json.JSONDecodeError:
                                print(f"    Warning: Skipping invalid JSON line in {in_path}: {line.strip()}")
                except FileNotFoundError:
                    print(f"    Error: Input file not found - {in_path}")
                except Exception as e:
                    print(f"    Error reading file {in_path}: {e}")
        print(f"Successfully combined files into {output_filepath}")
    except Exception as e:
        print(f"Error writing to output file {output_filepath}: {e}")

if __name__ == '__main__':
    OUTPUTS_DIR = 'outputs'
    COMBINED_OUTPUT_FILE = os.path.join(OUTPUTS_DIR, "combined_empathy_dataset.jsonl")

    # Ensure the outputs directory exists
    if not os.path.exists(OUTPUTS_DIR):
        print(f"Error: The '{OUTPUTS_DIR}' directory does not exist.")
        exit(1)

    # Find all .jsonl files in the outputs directory
    all_jsonl_files = [
        os.path.join(OUTPUTS_DIR, f)
        for f in os.listdir(OUTPUTS_DIR)
        if f.endswith('.jsonl') and f != os.path.basename(COMBINED_OUTPUT_FILE)
    ]

    if not all_jsonl_files:
        print(f"No .jsonl files found in the '{OUTPUTS_DIR}' directory to combine (excluding {os.path.basename(COMBINED_OUTPUT_FILE)}).")
    else:
        # Run the combiner
        combine_jsonl_files(all_jsonl_files, COMBINED_OUTPUT_FILE)

        # Verify the combined file (optional)
        if os.path.exists(COMBINED_OUTPUT_FILE):
            print(f"\nContent of {COMBINED_OUTPUT_FILE} (first 5 lines):")
            with open(COMBINED_OUTPUT_FILE, 'r', encoding='utf-8') as f:
                for i, line in enumerate(f):
                    if i >= 5:
                        break
                    print(line.strip())
            print("...")
