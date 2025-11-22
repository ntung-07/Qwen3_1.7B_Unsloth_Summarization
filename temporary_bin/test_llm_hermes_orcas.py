import json
import os
import time
import asyncio
import aiohttp
from pathlib import Path
from statistics import mean
from datasets import load_dataset
from rouge_score import rouge_scorer
from tqdm import tqdm
import pandas as pd


# --- CONFIGURATION ---

# The URL of your vLLM server's OpenAI-compatible endpoint
VLLM_API_URL = "http://localhost:8001/v1/chat/completions"
BATCH_SIZE = 32  # <-- Set batch size to 32

# Parameters for the LLM call
LLM_PARAMS = {
    "model": "Qwen/Qwen3-4B-Instruct-2507", # NOTE: ADJUSTED
    "max_tokens": 4000,
    "temperature": 0.5,
}

# --- ASYNCHRONOUS API CALL ---
async def async_query_vllm_api(session: aiohttp.ClientSession, original_data: dict) -> tuple[str, float, dict]:
    """
    Asynchronously queries the vLLM server.

    Args:
        session: The aiohttp client session.
        original_data: The dictionary containing the text and gold summary.

    Returns:
        A tuple containing:
        - The generated summary text (str).
        - The time taken for the API call in seconds (float).
        - The original data passed in, for result correlation.
    """
    text = original_data["text"]
    payload = {
        "model": LLM_PARAMS["model"],
        "messages": [{
            "role": "user",
            "content": f"You are an expert at text summarizing. Summarize the following text:\n\n```text\n{text}```\n\nCreate a accurate, concise summary that captures all key information, maintains factual accuracy and preserves important details, numbers and names.\n\nSummary: " # removed "using Vietnamese" as the data is in English NOTE: this is temporary
            #NOTE: Adjusted, this is far different from the original
        }],
        "max_tokens": LLM_PARAMS["max_tokens"],
        "temperature": LLM_PARAMS["temperature"],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {"Content-Type": "application/json"}

    start_time = time.monotonic()
    generated_text = ""
    try:
        async with session.post(VLLM_API_URL, headers=headers, json=payload) as response:
            response.raise_for_status()
            response_json = await response.json()
            generated_text = response_json["choices"][0]["message"]["content"].strip()
    except aiohttp.ClientError as e:
        print(f"\nError during API call for title '{original_data.get('title', 'N/A')}': {e}")
        # Return empty string on failure
    except (KeyError, IndexError) as e:
        print(f"\nError parsing response for title '{original_data.get('title', 'N/A')}': {e}")
        
    end_time = time.monotonic()
    duration = end_time - start_time

    return generated_text, duration, original_data


def calculate_rouge_scores(generated: str, gold: str) -> dict:
    """Calculates ROUGE-1, ROUGE-2, and ROUGE-L scores."""
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    scores = scorer.score(gold, generated)
    
    flat_scores = {}
    for key, value in scores.items():
        flat_scores[f'{key}_precision'] = value.precision
        flat_scores[f'{key}_recall'] = value.recall
        flat_scores[f'{key}_f1'] = value.fmeasure
        
    return flat_scores


# def parse_file(file_path: Path) -> dict:
#     """Parses the input file and returns a dictionary."""
#     with open(file_path, 'r', encoding='utf-8') as f:
#         data = f.read().strip()
        
#     line_texts = data.split('\n\n')
#     title = line_texts[0].strip().replace("_", " ")
#     gold_summary = line_texts[1].strip().replace("_", " ")
#     text = "\n".join(line_texts[2:]).strip().replace("_", " ")
#     return {"text": text, "gold_summary": gold_summary, "title": title}


async def main():
    """Main asynchronous function to run the evaluation pipeline."""
    input_dir = "baongoc1312/hermer_orcas" # NOTE: changed
    output_details_file = "test_results/hermes_orcas/qwen4b_details.jsonl" # NOTE: changed
    output_summary_file = "test_results/hermes_orcas/qwen4b_summary.json" # NOTE: changed

    # --- 1. PRE-LOAD ALL DATA ---
    print(f"Loading data from '{input_dir}'...")
    ds = load_dataset("baongoc1312/hermer_orcas")
    all_data_to_process = []
    for i, item in enumerate(ds['train']):
        all_data_to_process.append({
            "text": item["input_text"],
            "gold_summary": item["target_text"],
            "title": str(i)
        })
    

    # --- 2. PROCESS DATA IN BATCHES ---
    all_results = []
    total_processing_start_time = time.monotonic()

    print(f"Starting evaluation on {len(all_data_to_process)} items in batches of {BATCH_SIZE}...")
    
    # Use a single aiohttp session for all requests for connection pooling
    async with aiohttp.ClientSession() as session:
        # Open the output file once and write results as they come in
        with open(output_details_file, 'w', encoding='utf-8') as outfile_details:
            # Create a tqdm progress bar that iterates over batches
            for i in tqdm(range(0, len(all_data_to_process), BATCH_SIZE), desc="Processing Batches"):
                batch_data = all_data_to_process[i:i + BATCH_SIZE]
                
                # Create a list of async tasks for the current batch
                tasks = [
                    asyncio.create_task(async_query_vllm_api(session, data_item))
                    for data_item in batch_data
                ]
                
                # Run all tasks in the batch concurrently and wait for them to finish
                batch_results = await asyncio.gather(*tasks)

                # Process the results from the completed batch
                for generated_summary, llm_time, original_data in batch_results:
                    gold_summary = original_data["gold_summary"]

                    # Calculate ROUGE scores
                    rouge_scores = calculate_rouge_scores(generated_summary, gold_summary)

                    # Record all data for this item
                    item_result = {
                        "title": original_data["title"],
                        "gold_summary": gold_summary,
                        "generated_summary": generated_summary,
                        "metrics": {
                            "llm_time_seconds": llm_time,
                            **rouge_scores
                        }
                    }
                    all_results.append(item_result)

                    # Write the detailed record to the output JSONL file immediately
                    outfile_details.write(json.dumps(item_result, ensure_ascii=False) + '\n')

    total_processing_end_time = time.monotonic()

    # --- 3. AGGREGATE AND REPORT RESULTS ---
    # (This part is the same as your original script)
    if not all_results:
        print("No valid items were processed. Exiting.")
        return

    avg_metrics = {}
    metric_keys = all_results[0]["metrics"].keys()
    for key in metric_keys:
        avg_metrics[f"avg_{key}"] = mean(item["metrics"][key] for item in all_results)

    overall_report = {
        "dataset_info": {"input_dir": input_dir, "num_items_processed": len(all_results)},
        "performance_metrics": {
            "total_processing_time_seconds": total_processing_end_time - total_processing_start_time,
            "total_llm_api_time_seconds": sum(item["metrics"]["llm_time_seconds"] for item in all_results),
            "avg_time_per_item_seconds": (total_processing_end_time - total_processing_start_time) / len(all_results),
            "throughput_items_per_sec": len(all_results) / (total_processing_end_time - total_processing_start_time),
        },
        "rouge_scores_summary": {
            "avg_rouge1_f1": avg_metrics["avg_rouge1_f1"], "avg_rouge1_precision": avg_metrics["avg_rouge1_precision"], "avg_rouge1_recall": avg_metrics["avg_rouge1_recall"],
            "avg_rouge2_f1": avg_metrics["avg_rouge2_f1"], "avg_rouge2_precision": avg_metrics["avg_rouge2_precision"], "avg_rouge2_recall": avg_metrics["avg_rouge2_recall"],
            "avg_rougeL_f1": avg_metrics["avg_rougeL_f1"], "avg_rougeL_precision": avg_metrics["avg_rougeL_precision"], "avg_rougeL_recall": avg_metrics["avg_rougeL_recall"],
        }
    }

    with open(output_summary_file, 'w', encoding='utf-8') as f:
        json.dump(overall_report, f, indent=4, ensure_ascii=False)

    print("\n" + "="*50)
    print("           EVALUATION SUMMARY")
    print("="*50)
    print(f"Processed {overall_report['dataset_info']['num_items_processed']} items from '{input_dir}'.")
    print(f"\n--- Performance ---")
    print(f"Total processing time: {overall_report['performance_metrics']['total_processing_time_seconds']:.2f}s")
    print(f"Throughput: {overall_report['performance_metrics']['throughput_items_per_sec']:.2f} items/sec")
    
    print(f"\n--- ROUGE Scores (Average) ---")
    summary = overall_report['rouge_scores_summary']
    print(f"ROUGE-1: F1 {summary['avg_rouge1_f1']:.4f} | P {summary['avg_rouge1_precision']:.4f} | R {summary['avg_rouge1_recall']:.4f}")
    print(f"ROUGE-2: F1 {summary['avg_rouge2_f1']:.4f} | P {summary['avg_rouge2_precision']:.4f} | R {summary['avg_rouge2_recall']:.4f}")
    print(f"ROUGE-L: F1 {summary['avg_rougeL_f1']:.4f} | P {summary['avg_rougeL_precision']:.4f} | R {summary['avg_rougeL_recall']:.4f}")

    print("\n" + "="*50)
    print(f"Detailed results saved to: {output_details_file}")
    print(f"Overall summary saved to:  {output_summary_file}")

if __name__ == "__main__":
    # Run the main asynchronous function
    asyncio.run(main())