import random
import json
import time
from datetime import datetime
from generator import (
    generate_rich_vignette,
    run_simulation,
    EMOTIONS,
    RELATIONSHIPS,
    SETTINGS
)

def generate_single_conversation(id: None):
    """Generate one conversation, return the dataset entry or None if failed"""
    emo = random.choice(EMOTIONS)
    rel = random.choice(RELATIONSHIPS)
    setting = random.choice(SETTINGS)
    
    print(f"\n{'='*60}")
    print(f"Emotion: {emo} | Relationship: {rel}")
    print(f"Setting: {setting}")
    print(f"{'='*60}")
    
    vignette = generate_rich_vignette(emo, rel, setting)
    
    if not vignette:
        print("❌ Failed to generate vignette")
        return None
    
    print(f"Situation: {vignette.situation}")
    print(f"Speaker: ({vignette.speaker_bio})")
    print(f"Listener: ({vignette.listener_bio})")
    
    dialogue = run_simulation(vignette, emo, rel)
    
    if not dialogue or len(dialogue) < 5:  # Minimum quality check
        print("❌ Dialogue too short or failed")
        return None
    
    dataset_entry = {
        "id": id if id else 0,
        "meta": {
            "emotion": emo,
            "relationship": rel,
            "setting": setting
        },
        "vignette": {
            "speaker_bio": vignette.speaker_bio,
            "listener_bio": vignette.listener_bio,
            "situation": vignette.situation,
            #"opening_line": vignette.opening_line
        },
        "conversation": dialogue
    }
    
    print(f"✅ Generated conversation with {len(dialogue)} turns")
    return dataset_entry

def run_batch_generation(num_conversations, output_file="empathy_dataset.jsonl", 
                        max_retries=3, delay_between=2):
    """
    Generate multiple conversations and save to file
    
    Args:
        num_conversations: Number of successful conversations to generate
        output_file: Output JSONL file path
        max_retries: How many times to retry a failed generation
        delay_between: Seconds to wait between generations (to avoid rate limits)
    """
    
    print(f"\n{'='*60}")
    print(f"🚀 Starting Batch Generation")
    print(f"{'='*60}")
    print(f"Target: {num_conversations} conversations")
    print(f"Output: {output_file}")
    print(f"{'='*60}\n")
    
    successful = 0
    failed = 0
    total_attempts = 0
    
    stats = {
        "emotions": {},
        "relationships": {},
        "settings": {}
    }
    
    start_time = time.time()
    
    # will clear file if it already exists
    with open(output_file, "w") as f:
        pass
    
    while successful < num_conversations:
        total_attempts += 1
        
        print(f"\n📊 Progress: {successful}/{num_conversations} successful | {failed} failed | Attempt #{total_attempts}")
        
        retry_count = 0
        entry = None
        
        while retry_count < max_retries and entry is None:
            try:
                entry = generate_single_conversation(successful)
                
                if entry:
                    # Save immediately
                    with open(output_file, "a") as f:
                        f.write(json.dumps(entry) + "\n")
                    
                    successful += 1
                    
                    # Update stats
                    emo = entry["meta"]["emotion"]
                    rel = entry["meta"]["relationship"]
                    setting = entry["meta"]["setting"]
                    
                    stats["emotions"][emo] = stats["emotions"].get(emo, 0) + 1
                    stats["relationships"][rel] = stats["relationships"].get(rel, 0) + 1
                    stats["settings"][setting] = stats["settings"].get(setting, 0) + 1
                    
                else:
                    retry_count += 1
                    if retry_count < max_retries:
                        print(f"⚠️ Retrying... ({retry_count}/{max_retries})")
                        time.sleep(delay_between)
                    
            except Exception as e:
                print(f"❌ Error during generation: {e}")
                retry_count += 1
                if retry_count < max_retries:
                    print(f"⚠️ Retrying... ({retry_count}/{max_retries})")
                    time.sleep(delay_between)
        
        if retry_count >= max_retries and entry is None:
            failed += 1
            print(f"❌ Failed after {max_retries} retries")
        
        # Delay between successful generations
        if successful < num_conversations:
            time.sleep(delay_between)
    
    elapsed_time = time.time() - start_time
    
    # Final Report
    print(f"\n{'='*60}")
    print(f"✅ BATCH GENERATION COMPLETE")
    print(f"{'='*60}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Total Attempts: {total_attempts}")
    print(f"Success Rate: {(successful/total_attempts)*100:.1f}%")
    print(f"Time Elapsed: {elapsed_time/60:.1f} minutes")
    print(f"Average Time per Conversation: {elapsed_time/successful:.1f} seconds")
    print(f"\n📊 Distribution Statistics:")
    print(f"\nTop 5 Emotions:")
    for emo, count in sorted(stats["emotions"].items(), key=lambda x: x[1], reverse=True)[:5]:
        print(f"  {emo}: {count}")
    print(f"\nRelationships:")
    for rel, count in sorted(stats["relationships"].items(), key=lambda x: x[1], reverse=True):
        print(f"  {rel}: {count}")
    print(f"\nTop 5 Settings:")
    for setting, count in sorted(stats["settings"].items(), key=lambda x: x[1], reverse=True)[:5]:
        print(f"  {setting}: {count}")
    print(f"\n{'='*60}")
    print(f"Dataset saved to: {output_file}")
    print(f"{'='*60}\n")

def verify_dataset(file_path):
    """Load and verify the dataset"""
    print(f"\n🔍 Verifying dataset: {file_path}")
    
    entries = []
    with open(file_path, "r") as f:
        for line in f:
            entries.append(json.loads(line))
    
    print(f"✅ Total entries: {len(entries)}")
    
    # Check for issues
    short_conversations = [e for e in entries if len(e["conversation"]) < 4]
    if short_conversations:
        print(f"⚠️ {len(short_conversations)} conversations have fewer than 4 turns")
    
    return entries

if __name__ == "__main__":
    NUM_CONVERSATIONS = 10000
    OUTPUT_FILE = "empathy_dataset.jsonl"
    
    # Generate the dataset
    run_batch_generation(
        num_conversations=NUM_CONVERSATIONS,
        output_file=OUTPUT_FILE,
        max_retries=3,
        delay_between=2
    )
    
    # Verify the output
    verify_dataset(OUTPUT_FILE)