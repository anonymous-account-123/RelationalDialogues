import json
import pandas as pd
from scipy import stats

judge_results_file = f"JudgeResults.jsonl"
input_file = f"RelationalDialogues.jsonl"

results = []
with open(judge_results_file, 'r', encoding='utf-8') as f:
    for line in f:
        results.append(json.loads(line))

with open(input_file, 'r', encoding='utf-8') as f:
    all_data = [json.loads(line) for line in f]

df_results = pd.DataFrame(results)
df_results['emotion'] = df_results['id'].apply(lambda x: next((item['meta']['emotion'] for item in all_data if item['id'] == x), 'Unknown'))


print("--- Overall Analysis ---")

# Calculate Win Rates
win_counts = df_results['winner'].value_counts()
total_evaluations = len(df_results)

print("\n--- Overall Win Rates ---")
for winner_type, count in win_counts.items():
    percentage = (count / total_evaluations) * 100
    print(f"{winner_type}: {count} ({percentage:.2f} %)")

# Calculate Average Scores for each dimension
dimensions = ['emotion_recognition', 'perspective_taking', 'emotional_contagion']

print("\n--- Overall Average Scores (Finetuned Model) ---")
for dim in dimensions:
    avg_score = df_results['ft_scores'].apply(lambda x: x[dim]).mean()
    print(f"{dim.replace('_', ' ').title()}: {avg_score:.2f}")

print("\n--- Overall Average Scores (Base Model) ---")
for dim in dimensions:
    avg_score = df_results['base_scores'].apply(lambda x: x[dim]).mean()
    print(f"{dim.replace('_', ' ').title()}: {avg_score:.2f}")


print("\n--- Overall Statistical Significance (Wilcoxon Signed-Rank Test) ---")
print("(Comparing Finetuned vs. Base scores for each dimension)")
for dim in dimensions:
    ft_scores = df_results['ft_scores'].apply(lambda x: x[dim])
    base_scores = df_results['base_scores'].apply(lambda x: x[dim])
    # Use 'greater' alternative hypothesis to test if finetuned scores are significantly higher
    statistic, p_value = stats.wilcoxon(ft_scores, base_scores, alternative='greater')
    print(f"  {dim.replace('_', ' ').title()}: ")
    print(f"    Statistic = {statistic:.2f}, P-value = {p_value:.4f}")
    if p_value < 0.05:
        print(f"    (Finetuned model's {dim.replace('_', ' ').lower()} scores are significantly higher than Base model's)")
    else:
        print(f"    (No significant difference found or Finetuned scores are not significantly higher)")


print("\n--- Analysis by Emotion ---")
unique_emotions = df_results['emotion'].unique()

for emotion in sorted(unique_emotions):
    df_emotion = df_results[df_results['emotion'] == emotion]
    if len(df_emotion) == 0:
        continue

    print(f"\n### Emotion: {emotion.replace('_', ' ').title()} ({len(df_emotion)} examples) ###")

    emotion_win_counts = df_emotion['winner'].value_counts()
    emotion_total_evaluations = len(df_emotion)
    print("  Win Rates:")
    for winner_type, count in emotion_win_counts.items():
        percentage = (count / emotion_total_evaluations) * 100
        print(f"    {winner_type}: {count} ({percentage:.2f} %)")

    print("  Average Scores (Finetuned Model):")
    for dim in dimensions:
        avg_score = df_emotion['ft_scores'].apply(lambda x: x[dim]).mean()
        print(f"    {dim.replace('_', ' ').title()}: {avg_score:.2f}")

    print("  Average Scores (Base Model):")
    for dim in dimensions:
        avg_score = df_emotion['base_scores'].apply(lambda x: x[dim]).mean()
        print(f"    {dim.replace('_', ' ').title()}: {avg_score:.2f}")

print("\n✅ All Analysis Complete!")