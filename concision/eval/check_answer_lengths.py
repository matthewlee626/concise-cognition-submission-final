import json
import os
import numpy as np
from transformers import AutoTokenizer
import matplotlib.pyplot as plt

# Path to the samples files
sample_files = {
    "distilled-qwen": "/home/ubuntu/ConciseCognition/outputs/distilled-qwen/deepseek-ai__DeepSeek-R1-Distill-Qwen-1.5B/samples_gsm8k_cot_2025-03-13T06-08-07.981667.jsonl",
    "grpo-beta-0.001": "/home/ubuntu/ConciseCognition/outputs/grpo-beta-0.001/BabyChou__Deepseek-R1-Distill-Qwen-1.5B-GSM8K-GRPO-beta-0.001/samples_gsm8k_cot_2025-03-13T06-04-19.812055.jsonl",
    "grpo-len-corrected": "/home/ubuntu/ConciseCognition/outputs/grpo-len-corrected/__home__ubuntu__ConciseCognition__checkpoints__Deepseek-R1-Distill-Qwen-1.5B-GRPO/samples_gsm8k_cot_2025-03-13T06-01-58.916943.jsonl"
}

# Load the Llama 3 tokenizer
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")

def process_samples_file(file_path):
    """Process a samples file and return statistics about answer lengths."""
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return None
    
    answer_lengths = []
    
    with open(file_path, 'r') as f:
        for line in f:
            try:
                sample = json.loads(line.strip())
                if "resps" in sample:
                    answer = sample["resps"][0][0]
                    # Tokenize the answer
                    tokens = tokenizer.encode(answer)
                    answer_lengths.append(len(tokens))
            except json.JSONDecodeError:
                print(f"Error decoding JSON in {file_path}")
                continue
    
    if not answer_lengths:
        print(f"No answers found in {file_path}")
        return None
    
    stats = {
        "count": len(answer_lengths),
        "mean": np.mean(answer_lengths),
        "median": np.median(answer_lengths),
        "min": np.min(answer_lengths),
        "max": np.max(answer_lengths),
        "std": np.std(answer_lengths),
        "p25": np.percentile(answer_lengths, 25),
        "p75": np.percentile(answer_lengths, 75),
        "p90": np.percentile(answer_lengths, 90),
        "all_lengths": answer_lengths
    }
    
    return stats

# Process each samples file
results = {}
for model_name, file_path in sample_files.items():
    print(f"\nProcessing {model_name}...")
    stats = process_samples_file(file_path)
    if stats:
        results[model_name] = stats
        print(f"  Count: {stats['count']}")
        print(f"  Mean length: {stats['mean']:.2f} tokens")
        print(f"  Median length: {stats['median']:.2f} tokens")
        print(f"  Min length: {stats['min']} tokens")
        print(f"  Max length: {stats['max']} tokens")
        print(f"  Standard deviation: {stats['std']:.2f} tokens")
        print(f"  25th percentile: {stats['p25']:.2f} tokens")
        print(f"  75th percentile: {stats['p75']:.2f} tokens")
        print(f"  90th percentile: {stats['p90']:.2f} tokens")

# Create a histogram of answer lengths for each model
plt.figure(figsize=(12, 8))
for model_name, stats in results.items():
    plt.hist(stats["all_lengths"], alpha=0.5, bins=30, label=model_name)

plt.xlabel("Answer Length (tokens)")
plt.ylabel("Frequency")
plt.title("Distribution of Answer Lengths by Model")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("answer_length_distribution.png")
print("\nSaved histogram to answer_length_distribution.png") 