from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
import json
import random
import os
from tqdm import tqdm

# --- CONFIGURATION ---
llm = ChatOpenAI(
    model=os.environ["MODEL"],
    openai_api_base=os.environ["OPENAI_API_BASE"],
    openai_api_key=os.environ["OPENAI_API_KEY"],
    temperature=0.1,  # low temperature for consistent evaluation
    request_timeout=120,
    max_tokens=1500,
    max_retries=2,
)

input_file = f"experiment_results_comparison_8b_noemotionlabel.jsonl"
output_file = f"judge_results_theory_aligned_8b_noemotionlabel.jsonl"

def get_judge_prompt(example, model_a_text, model_b_text):
    return f"""You are a specialized linguistic evaluator analyzing which response demonstrates the best empathy based on the dimensions below.

### CONTEXT:
- **Speaker Persona:** {example['vignette']['speaker_bio']}
- **Listener Persona:** {example['vignette']['listener_bio']}
- **Relationship:** {example['meta']['relationship']}
- **Situation (The Stimulus):** {example['vignette']['situation']}
- **History:** {" | ".join(example['conversation_history'])}

### EVALUATION CRITERIA:
Evaluate both responses on a scale of 1-5 for the following three dimensions:

1. **Emotion Recognition:** Does the agent recognize the specific emotion from context and the stimuli/inputs (the situation)? It should acknowledge the emotional state conveyed through the conversation, not just rely on explicit labels.

2. **Perspective-Taking:** Does the agent model the speaker's thoughts and inference processes? It must contextualize the emotion within the speaker's preferences, personality, and goals. Perspective-taking relates emotion to the conversation context and the speaker's specific circumstances.

3. **Emotional Contagion:** Does the agent convey an appropriate artificial sense of experiencing an emotion responsive to the one conveyed? It should generate a response that feels like an active, appropriate reaction to the perceived emotional cues.

Penalize responses for having any 'fluff' or too much flowery language.

### IMPORTANT: Keep your justification under 150 words and be concise.

### RESPONSES:
[Response A]: "{model_a_text}"
[Response B]: "{model_b_text}"

### OUTPUT FORMAT (Strict JSON):
You must respond with valid JSON only, no additional text. Use this exact format:
{{
  "justification": "Explain how each model succeeded or failed at each dimension, focusing especially on Perspective-taking and Emotional Contagion.",
  "scores_a": {{
      "emotion_recognition": <int between 1-5>,
      "perspective_taking": <int between 1-5>,
      "emotional_contagion": <int between 1-5>
  }},
  "scores_b": {{
    "emotion_recognition": <int between 1-5>,
    "perspective_taking": <int between 1-5>,
    "emotional_contagion": <int between 1-5>
  }},
  "winner": "<Response A, Response B, or Tie>"
}}"""

with open(input_file, 'r') as f:
    data = [json.loads(line) for line in f]

totals = {"Finetuned": 0, "Base": 0, "Tie": 0}
count = 0
with open(output_file, 'w', encoding='utf-8') as f_out:
    for entry in tqdm(data, desc="Evaluating with LangChain"):
        # Randomize order to avoid position bias
        is_swapped = random.random() > 0.5
        a_text = entry['finetuned_response'] if is_swapped else entry['base_model_response']
        b_text = entry['base_model_response'] if is_swapped else entry['finetuned_response']

        try:
            messages = [
                SystemMessage(content="You are an expert empathy evaluator. Respond only with valid JSON."),
                HumanMessage(content=get_judge_prompt(entry, a_text, b_text))
            ]

            response = llm.invoke(messages)
            res = json.loads(response.content)

            # unswap scores if needed
            if is_swapped:
                ft_scores, base_scores = res['scores_a'], res['scores_b']
                winner = "Finetuned" if res['winner'] == "Response A" else "Base" if res['winner'] == "Response B" else "Tie"
            else:
                base_scores, ft_scores = res['scores_a'], res['scores_b']
                winner = "Finetuned" if res['winner'] == "Response B" else "Base" if res['winner'] == "Response A" else "Tie"

            record = {
                "id": entry['id'],
                "winner": winner,
                "justification": res['justification'],
                "ft_scores": ft_scores,
                "base_scores": base_scores
            }

            # live score display
            totals[winner] += 1
            count += 1
            print(f"  FT Win Rate: {totals['Finetuned']/(count)*100:.1f}%")

            # Write, Flush, and Sync
            f_out.write(json.dumps(record) + "\n")
            f_out.flush()
            os.fsync(f_out.fileno())

        except json.JSONDecodeError as e:
            print(f"JSON Error on ID {entry['id']}: {e}")
            print(f"Raw response: {response.content[:200]}")
            continue
        except Exception as e:
            print(f"Error on ID {entry['id']}: {e}")
            continue

print(f"\n✅ Evaluation complete! Results saved to: {output_file}")