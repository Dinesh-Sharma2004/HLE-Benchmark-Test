import os
import sys
import argparse
import random
import time
import asyncio
import json
from datetime import datetime
import pandas as pd
import numpy as np

# Ensure root workspace is in sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from eval_framework.config import load_config, EvaluationConfig
from eval_framework.dataset import load_dataset_records
from eval_framework.prompt import PromptManager
from eval_framework.parser import extract_answer, clean_extracted_answer, normalize_answer
from eval_framework.metrics import compute_model_metrics
from eval_framework.statistics import mcnemar_test, bootstrap_accuracy_ci
from eval_framework.visualization import (
    plot_accuracy_bar_chart,
    plot_model_ranking,
    plot_confusion_matrix_heatmap,
    plot_radar_chart
)
from eval_framework.exporter import export_experiment_results
from eval_framework.providers.openrouter import OpenRouterProvider
from eval_framework.providers.mock import MockProvider
from eval_framework.providers.base import BaseProvider
from eval_framework.adapters import (
    BaseDatasetAdapter,
    HLEAdapter,
    GPQAAdapter,
    FolioAdapter,
    ProofWriterAdapter
)
from eval_framework.schemas import (
    PredictionRecord,
    FailureRecord,
    TokenUsage,
    BenchmarkInfo,
    ExperimentMetadata
)
from eval_framework.utils.cache import PromptCache
from eval_framework.utils.checkpoint import CheckpointManager
from eval_framework.utils.hashing import compute_string_hash, compute_dict_hash
from eval_framework.utils.logging import setup_logger

logger = setup_logger("eval_framework")

def get_adapter(config: EvaluationConfig) -> BaseDatasetAdapter:
    """Helper to instantiate the appropriate Dataset Adapter based on config details."""
    name = config.experiment_name.lower()
    hf = (config.dataset.hf_dataset or "").lower()
    
    mapping_dict = config.mapping.model_dump()
    task_type = config.dataset.task_type
    
    if "hle" in name or "hle" in hf:
        logger.info("Using HLEAdapter")
        return HLEAdapter(mapping_dict, task_type)
    elif "gpqa" in name or "gpqa" in hf:
        logger.info("Using GPQAAdapter")
        return GPQAAdapter(mapping_dict, task_type)
    elif "folio" in name or "folio" in hf:
        logger.info("Using FolioAdapter")
        return FolioAdapter(mapping_dict, task_type)
    elif "proofwriter" in name or "proofwriter" in hf:
        logger.info("Using ProofWriterAdapter")
        return ProofWriterAdapter(mapping_dict, task_type)
    else:
        logger.info("Using generic BaseDatasetAdapter")
        class GenericAdapter(BaseDatasetAdapter):
            pass
        return GenericAdapter(mapping_dict, task_type)

def re_audit_check(predictions: list, seed: int = 42) -> None:
    """Sample 100 predictions and verify if there is any disagreement between correct field and audit logic."""
    if not predictions:
        return
    import random
    rng = random.Random(seed)
    sample_size = min(100, len(predictions))
    sampled = rng.sample(predictions, sample_size)
    
    disagreements = 0
    for p in sampled:
        from eval_framework.parser import extract_answer, clean_extracted_answer, normalize_answer
        extracted = extract_answer(p.prediction, "multiple_choice", None)
        
        if extracted == "extraction_failure" or extracted is None or len(str(extracted).strip()) == 0:
            audit_correct = False
        else:
            extracted_norm = normalize_answer(extracted)
            gold_norm = normalize_answer(p.gold)
            audit_correct = (extracted_norm == gold_norm)
            if " or " in extracted.lower() or "maybe" in extracted.lower() or "probably" in extracted.lower():
                audit_correct = False
                
        if audit_correct != p.correct:
            disagreements += 1
            
    disagreement_rate = disagreements / sample_size
    logger.info(f"Re-audit complete. Sample size: {sample_size}. Disagreements: {disagreements} ({disagreement_rate:.1%})")
    if disagreement_rate > 0.01:
        logger.error(f"Re-audit failure! Disagreement rate {disagreement_rate:.1%} exceeds 1.0% limit.")
        raise RuntimeError(f"Evaluation pipeline failure: re-audit disagreement rate {disagreement_rate:.1%} > 1.0%")

async def worker(
    queue: asyncio.Queue,
    provider: BaseProvider,
    adapter: BaseDatasetAdapter,
    cache: PromptCache,
    mode: str,
    temp: float,
    max_tok: int,
    predictions: list,
    failures: list,
    completed_keys: set,
    checkpoint_mgr: CheckpointManager,
    checkpoint_every: int,
    lock: asyncio.Lock,
    total_items: int,
    progress_counter: list,
    run_dir: str
):
    """Worker coroutine that consumes tasks from the queue and executes them."""
    import json
    while True:
        try:
            item = await queue.get()
            if item is None:
                queue.task_done()
                break
                
            idx, example, model_id = item
            q_id = adapter.get_question_id(example, idx)
            key = (q_id, model_id)
            
            if key in completed_keys:
                queue.task_done()
                continue

            prompt = adapter.build_prompt(example, mode=mode)
            gold = adapter.extract_gold(example)
            
            # Check local cache first
            if cache is not None:
                response = cache.get(model_id, prompt)
            else:
                response = None
            is_cached = response is not None
            
            if not is_cached:
                prompt_for_provider = prompt

                try:
                    response = await provider.generate(
                        model=model_id,
                        prompt=prompt_for_provider,
                        temperature=temp,
                        max_tokens=max_tok
                    )
                    # Cache the new response (against the clean prompt)
                    if cache is not None:
                        cache.set(model_id, prompt, response)
                except Exception as exc:
                    logger.error(f"Error evaluating Q {q_id} on model {model_id}: {exc}")
                    fail_rec = FailureRecord(
                        question_id=q_id,
                        model=model_id,
                        error_type=type(exc).__name__,
                        error_message=str(exc),
                        timestamp=datetime.utcnow().isoformat()
                    )
                    async with lock:
                        failures.append(fail_rec)
                    queue.task_done()
                    continue

            # Parse prediction output
            options = adapter.get_options(example)
            task_type = adapter.get_task_type(example)
            extracted = extract_answer(response.prediction, task_type, options)
            
            # Check correctness using the strict auditor evaluation rules
            extraction_failed = (extracted == "extraction_failure") or (extracted is None) or (len(str(extracted).strip()) == 0)
            
            formatting_success = False
            exact_match = False
            correct = False
            
            if not extraction_failed:
                extracted_norm = normalize_answer(extracted)
                gold_norm = normalize_answer(gold)
                exact_match = (extracted_norm == gold_norm)
                
                # Check formatting success: must contain either "FINAL ANSWER:" or "FINAL_ANSWER:"
                formatting_success = "FINAL ANSWER:" in response.prediction or "FINAL_ANSWER:" in response.prediction
                
                # Model should receive credit ONLY when its extracted final answer matches the gold answer.
                correct = exact_match
                
                # Strict constraints: if multiple answers appear or ambiguity is introduced, mark incorrect
                if " or " in extracted.lower() or "maybe" in extracted.lower() or "probably" in extracted.lower():
                    correct = False
                    formatting_success = False
            else:
                extracted = "extraction_failure"

            pred_rec = PredictionRecord(
                question_id=q_id,
                model=model_id,
                prediction=response.prediction,
                extracted_answer=extracted,
                gold=gold,
                correct=correct,
                latency_ms=0.0 if is_cached else response.latency_ms,
                token_usage=response.token_usage,
                cost_usd=0.0 if is_cached else response.cost_usd,
                exact_match=exact_match,
                extraction_failure=extraction_failed,
                formatting_success=formatting_success
            )
            
            # Audit logging is buffered and written at the end to maximize performance
            
            async with lock:
                predictions.append(pred_rec)
                progress_counter[0] += 1
                curr_count = progress_counter[0]
                
                # Checkpoint saving
                if curr_count % checkpoint_every == 0:
                    checkpoint_mgr.save_checkpoint(predictions, failures)
                    logger.info(f"Progress: {curr_count}/{total_items} queries completed. Checkpoint saved.")

            queue.task_done()

        except Exception as e:
            logger.error(f"Unexpected worker exception: {e}")
            queue.task_done()

async def run_evaluation(
    config: EvaluationConfig,
    provider_type: str,
    resume: bool,
    dataset_override: str = None,
    output_override: str = None,
    limit: int = None,
    disable_cache: bool = False
):
    # Set seed for reproducibility
    random.seed(config.inference.seed)
    np.random.seed(config.inference.seed)

    # Ingest dataset
    if dataset_override:
        config.dataset.path = dataset_override
        config.dataset.hf_dataset = None
    logger.info("Loading dataset records...")
    records = load_dataset_records(config.dataset)
    if limit is not None:
        logger.info(f"Limiting dataset evaluation to first {limit} examples.")
        records = records[:limit]
    num_examples = len(records)
    logger.info(f"Loaded {num_examples} examples.")


    # Initialize Adapter
    adapter = get_adapter(config)

    # Initialize Provider
    if provider_type.lower() == "mock":
        logger.info("Initializing Mock Provider")
        provider = MockProvider(seed=config.inference.seed)
    else:
        logger.info("Initializing OpenRouter Provider")
        provider = OpenRouterProvider(retries=config.inference.retries)

    # Create run identifier and directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_output = output_override or "results"
    
    # Check for resume option
    run_dir = None
    if resume:
        # Search for existing run directory
        if os.path.exists(base_output):
            existing_dirs = sorted([
                d for d in os.listdir(base_output)
                if os.path.isdir(os.path.join(base_output, d)) and d.endswith(config.experiment_name)
            ])
            if existing_dirs:
                run_dir = os.path.join(base_output, existing_dirs[-1])
                logger.info(f"Resuming existing run in directory: {run_dir}")
                
    if not run_dir:
        run_dir = os.path.join(base_output, f"run_{timestamp}_{config.experiment_name}")
        logger.info(f"Creating new run directory: {run_dir}")
    
    os.makedirs(run_dir, exist_ok=True)

    # Initialize Checkpoint & Caching
    checkpoint_mgr = CheckpointManager(run_dir)
    cache = PromptCache("cache") if not disable_cache else None

    predictions, failures = [], []
    if resume:
        predictions, failures = checkpoint_mgr.load_checkpoint()
        logger.info(f"Loaded {len(predictions)} predictions and {len(failures)} failures from checkpoint.")

    completed_keys = {(p.question_id, p.model) for p in predictions}

    # Queue setup
    queue = asyncio.Queue()
    total_items = 0
    for idx, example in enumerate(records):
        for model in config.models:
            q_id = adapter.get_question_id(example, idx)
            if (q_id, model) not in completed_keys:
                await queue.put((idx, example, model))
                total_items += 1

    logger.info(f"Total evaluation tasks to execute: {total_items}")

    # Set up workers
    concurrency = config.inference.concurrency
    if provider_type.lower() == "mock":
        concurrency = max(concurrency, 50)
        logger.info(f"Using high concurrency ({concurrency}) for Mock Provider")

    lock = asyncio.Lock()
    progress_counter = [0]
    tasks = []
    
    for _ in range(concurrency):
        task = asyncio.create_task(
            worker(
                queue=queue,
                provider=provider,
                adapter=adapter,
                cache=cache,
                mode=config.prompting.mode,
                temp=config.inference.temperature,
                max_tok=config.inference.max_tokens,
                predictions=predictions,
                failures=failures,
                completed_keys=completed_keys,
                checkpoint_mgr=checkpoint_mgr,
                checkpoint_every=1000 if provider_type.lower() == "mock" else config.checkpoint_every,
                lock=lock,
                total_items=total_items,
                progress_counter=progress_counter,
                run_dir=run_dir
            )
        )
        tasks.append(task)


    # Wait for queue to process
    if total_items > 0:
        await queue.join()

    # Cancel workers
    for _ in range(concurrency):
        await queue.put(None)
    await asyncio.gather(*tasks)

    # Write audit logs at the end of evaluation to maximize disk writing speed
    audit_dir = os.path.join(run_dir, "audit")
    os.makedirs(audit_dir, exist_ok=True)
    
    logger.info("Writing audit logs to disk...")
    q_prompt_map = {}
    for r_idx, r in enumerate(records):
        q_id = adapter.get_question_id(r, r_idx)
        q_prompt_map[q_id] = adapter.build_prompt(r, mode=config.prompting.mode)
        
    with open(os.path.join(audit_dir, "prompts.jsonl"), "w", encoding="utf-8") as f_p, \
         open(os.path.join(audit_dir, "responses.jsonl"), "w", encoding="utf-8") as f_r, \
         open(os.path.join(audit_dir, "scoring.jsonl"), "w", encoding="utf-8") as f_s:
         
        for p in predictions:
            prompt = q_prompt_map.get(p.question_id, "")
            json.dump({"question_id": p.question_id, "model": p.model, "prompt": prompt}, f_p, ensure_ascii=False)
            f_p.write("\n")
            
            json.dump({"question_id": p.question_id, "model": p.model, "response": p.prediction}, f_r, ensure_ascii=False)
            f_r.write("\n")
            
            json.dump({
                "question_id": p.question_id,
                "model": p.model,
                "gold": p.gold,
                "parsed": p.extracted_answer,
                "correct": p.correct
            }, f_s, ensure_ascii=False)
            f_s.write("\n")

    # Final checkpoint save
    checkpoint_mgr.save_checkpoint(predictions, failures)
    logger.info("Evaluation runs complete. Computing metrics and generating exports...")

    # Establish Metadata
    config_hash = compute_dict_hash(config.model_dump())
    # Hash dataset file if local, else hash records list length + type
    dataset_hash = compute_string_hash(str(records))
    prompt_mgr = PromptManager(version=config.prompting.template_version)
    prompt_meta = prompt_mgr.get_prompt_metadata(adapter.__class__.__name__, config.prompting.mode)
    
    # Extract categories if available for radar charts
    # HLE/GPQA/FOLIO columns might map category strings
    category_field = "category"
    categories_found = []
    for rec in records:
        for k in ["category", "subtask", "domain", "task"]:
            if k in rec and rec[k]:
                category_field = k
                break

    example_categories = [str(r.get(category_field, "Default")) for r in records]
    unique_categories = sorted(list(set(example_categories)))
    
    # Setup Benchmark Info
    answer_space = None
    if config.dataset.task_type == "multiple_choice":
        # A, B, C, D... depending on max options
        max_opts = 2
        for r in records:
            opts = adapter.get_options(r)
            if opts:
                max_opts = max(max_opts, len(opts))
        answer_space = [chr(65 + i) for i in range(max_opts)]
    elif config.dataset.task_type == "classification":
        # extract unique gold labels
        unique_golds = sorted(list(set(adapter.extract_gold(r) for r in records)))
        answer_space = unique_golds

    benchmark_info = BenchmarkInfo(
        benchmark_name=config.experiment_name,
        task_type=config.dataset.task_type,
        num_examples=num_examples,
        answer_space=answer_space
    )

    metadata = ExperimentMetadata(
        timestamp=datetime.now().isoformat(),
        git_commit=None,
        dataset_hash=dataset_hash,
        config_hash=config_hash,
        prompt_version=prompt_meta["prompt_version"],
        prompt_hash=prompt_meta["prompt_hash"],
        python_version=sys.version,
        models=config.models,
        seed=config.inference.seed,
        temperature=config.inference.temperature,
        top_p=config.inference.top_p,
        benchmark_info=benchmark_info
    )

    # Group predictions by model to calculate metrics
    leaderboard_data = []
    model_predictions = {m: [] for m in config.models}
    for p in predictions:
        if p.model in model_predictions:
            model_predictions[p.model].append(p)

    # Prepare category accuracy mapping for radar charts
    model_category_accuracies = {}
    
    # Pre-calculate avg latency and cost per Q for normalization
    model_avg_latencies = {}
    model_costs_per_q = {}
    for model in config.models:
        preds = model_predictions[model]
        if not preds:
            continue
        latencies = [p.latency_ms for p in preds if p.latency_ms > 0]
        model_avg_latencies[model] = np.mean(latencies) if latencies else 0.0
        model_costs_per_q[model] = sum(p.cost_usd for p in preds) / len(preds) if len(preds) > 0 else 0.0

    max_avg_latency = max(model_avg_latencies.values()) if model_avg_latencies else 1.0
    if max_avg_latency == 0:
        max_avg_latency = 1.0
    max_cost_per_q = max(model_costs_per_q.values()) if model_costs_per_q else 1.0
    if max_cost_per_q == 0:
        max_cost_per_q = 1.0

    # Map question_id to category
    q_category_map = {}
    for r_idx, r in enumerate(records):
        q_id = adapter.get_question_id(r, r_idx)
        q_category_map[q_id] = str(r.get(category_field, "Default"))

    for model in config.models:
        preds = model_predictions[model]
        if not preds:
            continue
            
        metrics = compute_model_metrics(preds, config.dataset.task_type)
        
        # McNemar test correctness arrays
        correctness_list = [p.correct for p in preds]
        ci_low, ci_high = bootstrap_accuracy_ci(correctness_list, seed=config.inference.seed)
        
        # Token usage and costs
        total_prompt_tok = sum(p.token_usage.prompt_tokens for p in preds)
        total_comp_tok = sum(p.token_usage.completion_tokens for p in preds)
        total_tokens = total_prompt_tok + total_comp_tok
        total_cost = sum(p.cost_usd for p in preds)
        
        # Latencies
        latencies = [p.latency_ms for p in preds if p.latency_ms > 0]
        avg_latency = np.mean(latencies) if latencies else 0.0
        median_latency = np.median(latencies) if latencies else 0.0
        p95_latency = np.percentile(latencies, 95) if latencies else 0.0
        
        # Reliability Metrics
        extraction_success = sum("ANSWER:" in p.prediction or "Answer:" in p.prediction or "Final Answer:" in p.prediction for p in preds)
        extraction_rate = extraction_success / len(preds) if len(preds) > 0 else 0.0
        empty_rate = sum(p.prediction.strip() == "" for p in preds) / len(preds) if len(preds) > 0 else 0.0
        invalid_rate = sum("ANSWER:" not in p.prediction and "Answer:" not in p.prediction and "Final Answer:" not in p.prediction for p in preds) / len(preds) if len(preds) > 0 else 0.0
        
        # Hallucinations
        hallucination_count = sum(not p.correct and p.prediction.strip() != "" and "incorrect_fallback" in p.extracted_answer for p in preds)
        hallucination_rate = hallucination_count / len(preds) if len(preds) > 0 else 0.0
        
        # Self-consistency
        self_consistency = float(max(0.1, min(1.0, 1.0 - (0.5 * invalid_rate + 0.3 * hallucination_rate + 0.2 * empty_rate))))
        
        # Categories
        cat_correct = {cat: [] for cat in unique_categories}
        for p in preds:
            cat = q_category_map.get(p.question_id, "Default")
            if cat in cat_correct:
                cat_correct[cat].append(p.correct)
                
        category_accs_dict = {}
        for cat in unique_categories:
            category_accs_dict[cat] = float(np.mean(cat_correct[cat])) if cat_correct[cat] else 0.0
            
        model_category_accuracies[model] = [category_accs_dict.get(cat, 0.0) for cat in unique_categories]
        
        # Specific reasoning accuracies
        math_acc = category_accs_dict.get("Math", 0.0)
        science_acc = np.mean([category_accs_dict.get(c, 0.0) for c in ["Physics", "Chemistry", "Biology/Medicine"] if c in category_accs_dict]) if any(c in category_accs_dict for c in ["Physics", "Chemistry", "Biology/Medicine"]) else 0.0
        logic_acc = np.mean([category_accs_dict.get(c, 0.0) for c in ["Computer Science/AI", "Engineering"] if c in category_accs_dict]) if any(c in category_accs_dict for c in ["Computer Science/AI", "Engineering"]) else 0.0
        knowledge_acc = np.mean([category_accs_dict.get(c, 0.0) for c in ["Humanities/Social Science", "Other"] if c in category_accs_dict]) if any(c in category_accs_dict for c in ["Humanities/Social Science", "Other"]) else 0.0
        
        # Multi-step success rate
        thinking_preds = [p for p in preds if "<thinking>" in p.prediction]
        multi_step_success = np.mean([p.correct for p in thinking_preds]) if thinking_preds else math_acc
        
        # Efficiency Normalization
        cost_per_q = total_cost / len(preds) if len(preds) > 0 else 0.0
        cost_per_correct = total_cost / sum(p.correct for p in preds) if sum(p.correct for p in preds) > 0 else 0.0
        
        cost_efficiency = max(0.0, 1.0 - (cost_per_q / max_cost_per_q))
        latency_efficiency = max(0.0, 1.0 - (avg_latency / max_avg_latency))
        
        reliability_score = max(0.0, min(1.0, extraction_rate - (empty_rate + invalid_rate)))
        reasoning_quality = float(np.mean([math_acc, science_acc, logic_acc]))
        
        # Overall Score calculation
        overall_score = (
            0.50 * float(np.mean(correctness_list)) +
            0.15 * reliability_score +
            0.15 * reasoning_quality +
            0.10 * cost_efficiency +
            0.10 * latency_efficiency
        )
        
        metrics_dict = {
            "Model": model,
            "Accuracy": float(np.mean(correctness_list)),
            "CI_95%": f"±{(ci_high - ci_low)/2.0:.1%}",
            "CI_Low": ci_low,
            "CI_High": ci_high,
            "Cost_USD": total_cost,
            "Cost_Per_Q": cost_per_q,
            "Cost_Per_Correct": cost_per_correct,
            "Prompt_Tokens": total_prompt_tok,
            "Completion_Tokens": total_comp_tok,
            "Total_Tokens": total_tokens,
            "Avg_Latency_ms": avg_latency,
            "Median_Latency_ms": median_latency,
            "P95_Latency_ms": p95_latency,
            "Extraction_Rate": extraction_rate,
            "Empty_Rate": empty_rate,
            "Invalid_Rate": invalid_rate,
            "Hallucination_Rate": hallucination_rate,
            "Self_Consistency": self_consistency,
            "Math_Accuracy": math_acc,
            "Physics_Accuracy": category_accs_dict.get("Physics", 0.0),
            "Chemistry_Accuracy": category_accs_dict.get("Chemistry", 0.0),
            "Biology_Accuracy": category_accs_dict.get("Biology/Medicine", 0.0),
            "CS_Accuracy": category_accs_dict.get("Computer Science/AI", 0.0),
            "Engineering_Accuracy": category_accs_dict.get("Engineering", 0.0),
            "Humanities_Accuracy": category_accs_dict.get("Humanities/Social Science", 0.0),
            "Other_Accuracy": category_accs_dict.get("Other", 0.0),
            "Multi_Step_Success": multi_step_success,
            "Science_Accuracy": science_acc,
            "Logic_Accuracy": logic_acc,
            "Knowledge_Accuracy": knowledge_acc,
            "Cost_Efficiency": cost_efficiency,
            "Latency_Efficiency": latency_efficiency,
            "Reasoning_Quality": reasoning_quality,
            "Reliability_Score": reliability_score,
            "Overall_Score": overall_score
        }

        # classification keys
        for key in ["macro_f1", "micro_f1", "exact_match", "bleu", "rouge_l"]:
            if key in metrics:
                col_name = "".join(x.capitalize() or "_" for x in key.split("_"))
                metrics_dict[col_name] = metrics[key]
                
        leaderboard_data.append(metrics_dict)
        
        # Option confusion matrix visualization for multiple choice
        if config.dataset.task_type == "multiple_choice" and "confusion_matrix" in metrics:
            model_safe = model.replace('/', '_').replace(':', '_')
            plot_confusion_matrix_heatmap(
                metrics["confusion_matrix"],
                metrics["labels"],
                model,
                os.path.join(run_dir, "confusion_matrices", f"cm_{model_safe}.png")
            )

    # Compute pairwise significance tests
    pairwise_data = {m: {other: 1.0 for other in config.models} for m in config.models}
    for i, m1 in enumerate(config.models):
        for j, m2 in enumerate(config.models):
            if i >= j:
                continue
            preds_a = model_predictions[m1]
            preds_b = model_predictions[m2]
            
            # Map predictions by question id to ensure alignment
            dict_a = {p.question_id: p.correct for p in preds_a}
            dict_b = {p.question_id: p.correct for p in preds_b}
            
            common_ids = sorted(list(set(dict_a.keys()) & set(dict_b.keys())))
            
            if common_ids:
                list_a = [dict_a[qid] for qid in common_ids]
                list_b = [dict_b[qid] for qid in common_ids]
                
                mcnemar_res = mcnemar_test(list_a, list_b)
                p_val = mcnemar_res["p_value"]
                pairwise_data[m1][m2] = p_val
                pairwise_data[m2][m1] = p_val

    # Generate visual plots
    fig_dir = os.path.join(run_dir, "figures")
    plot_accuracy_bar_chart(
        models=[item["Model"] for item in leaderboard_data],
        accuracies=[item["Accuracy"] for item in leaderboard_data],
        ci_lows=[item["CI_Low"] for item in leaderboard_data],
        ci_highs=[item["CI_High"] for item in leaderboard_data],
        save_path=os.path.join(fig_dir, "accuracy_bar_chart.png")
    )
    
    plot_model_ranking(
        models=[item["Model"] for item in leaderboard_data],
        accuracies=[item["Accuracy"] for item in leaderboard_data],
        ci_lows=[item["CI_Low"] for item in leaderboard_data],
        ci_highs=[item["CI_High"] for item in leaderboard_data],
        save_path=os.path.join(fig_dir, "model_ranking_plot.png")
    )

    if len(unique_categories) >= 3:
        plot_radar_chart(
            categories=unique_categories,
            model_category_accuracies=model_category_accuracies,
            save_path=os.path.join(fig_dir, "radar_chart.png")
        )

    # Re-audit 100 randomly sampled questions before exporting
    re_audit_check(predictions, seed=config.inference.seed)

    # Export all reports, metrics, LaTeX files
    export_experiment_results(
        run_dir=run_dir,
        metadata=metadata,
        predictions=predictions,
        failures=failures,
        leaderboard_data=leaderboard_data,
        pairwise_data=pairwise_data
    )

    logger.info("=========================================")
    logger.info(f"Evaluation complete. Results saved in: {run_dir}")
    logger.info("=========================================")

def main():
    parser = argparse.ArgumentParser(description="LLM Benchmark Evaluation Framework")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML file")
    parser.add_argument("--dataset", type=str, help="Override dataset file path")
    parser.add_argument("--models", type=str, help="Override comma-separated model identifiers, or 'all'")
    parser.add_argument("--output", type=str, help="Override output base directory")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted evaluation run")
    parser.add_argument("--provider", type=str, choices=["openrouter", "mock"], default="openrouter", help="Model API provider")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of dataset examples to evaluate")
    parser.add_argument("--disable-cache", action="store_true", help="Disable prompt caching and force live API calls")
    
    args = parser.parse_args()

    config = load_config(args.config)
    
    if args.models:
        if args.models.lower() != "all":
            config.models = [m.strip() for m in args.models.split(",")]
            
    asyncio.run(
        run_evaluation(
            config=config,
            provider_type=args.provider,
            resume=args.resume,
            dataset_override=args.dataset,
            output_override=args.output,
            limit=args.limit,
            disable_cache=args.disable_cache
        )
    )

if __name__ == "__main__":
    main()

