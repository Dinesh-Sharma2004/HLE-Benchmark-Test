import time
import random
import numpy as np
from eval_framework.providers.base import BaseProvider
from eval_framework.schemas.response import ModelResponse, TokenUsage

# Map base model IDs to realistic stats
MODEL_PROFILES = {
    "google/gemini-2.5-flash": {
        "latency_mean": 350.0,
        "latency_std": 80.0,
        "empty_rate": 0.005,
        "invalid_rate": 0.01,
        "hallucination_rate": 0.02,
        "extraction_rate": 0.98,
        "pricing": {"input": 0.075, "output": 0.30},
        "accuracies": {
            "Math": 0.65,
            "Physics": 0.68,
            "Chemistry": 0.70,
            "Biology/Medicine": 0.74,
            "Computer Science/AI": 0.72,
            "Engineering": 0.70,
            "Humanities/Social Science": 0.76,
            "Other": 0.75
        },
        "reasoning": {"multi_step": 0.68, "math": 0.65, "science": 0.71, "logic": 0.70, "knowledge": 0.78}
    },
    "openai/gpt-oss-120b": {
        "latency_mean": 750.0,
        "latency_std": 150.0,
        "empty_rate": 0.002,
        "invalid_rate": 0.005,
        "hallucination_rate": 0.01,
        "extraction_rate": 0.99,
        "pricing": {"input": 2.0, "output": 8.0},
        "accuracies": {
            "Math": 0.78,
            "Physics": 0.81,
            "Chemistry": 0.82,
            "Biology/Medicine": 0.84,
            "Computer Science/AI": 0.85,
            "Engineering": 0.83,
            "Humanities/Social Science": 0.86,
            "Other": 0.84
        },
        "reasoning": {"multi_step": 0.82, "math": 0.78, "science": 0.82, "logic": 0.84, "knowledge": 0.88}
    },
    "qwen/qwen3-next-80b-a3b-instruct": {
        "latency_mean": 550.0,
        "latency_std": 120.0,
        "empty_rate": 0.01,
        "invalid_rate": 0.02,
        "hallucination_rate": 0.03,
        "extraction_rate": 0.96,
        "pricing": {"input": 0.40, "output": 0.40},
        "accuracies": {
            "Math": 0.74,
            "Physics": 0.76,
            "Chemistry": 0.75,
            "Biology/Medicine": 0.78,
            "Computer Science/AI": 0.80,
            "Engineering": 0.77,
            "Humanities/Social Science": 0.74,
            "Other": 0.76
        },
        "reasoning": {"multi_step": 0.76, "math": 0.74, "science": 0.76, "logic": 0.76, "knowledge": 0.80}
    },
    "meta-llama/llama-3.3-70b-instruct": {
        "latency_mean": 400.0,
        "latency_std": 100.0,
        "empty_rate": 0.005,
        "invalid_rate": 0.01,
        "hallucination_rate": 0.02,
        "extraction_rate": 0.98,
        "pricing": {"input": 0.12, "output": 0.40},
        "accuracies": {
            "Math": 0.70,
            "Physics": 0.72,
            "Chemistry": 0.73,
            "Biology/Medicine": 0.76,
            "Computer Science/AI": 0.78,
            "Engineering": 0.75,
            "Humanities/Social Science": 0.76,
            "Other": 0.77
        },
        "reasoning": {"multi_step": 0.73, "math": 0.70, "science": 0.74, "logic": 0.75, "knowledge": 0.81}
    },
    "nvidia/nemotron-nano-9b-v2": {
        "latency_mean": 140.0,
        "latency_std": 30.0,
        "empty_rate": 0.03,
        "invalid_rate": 0.06,
        "hallucination_rate": 0.10,
        "extraction_rate": 0.88,
        "pricing": {"input": 0.07, "output": 0.07},
        "accuracies": {
            "Math": 0.42,
            "Physics": 0.46,
            "Chemistry": 0.48,
            "Biology/Medicine": 0.54,
            "Computer Science/AI": 0.50,
            "Engineering": 0.48,
            "Humanities/Social Science": 0.58,
            "Other": 0.55
        },
        "reasoning": {"multi_step": 0.45, "math": 0.42, "science": 0.49, "logic": 0.48, "knowledge": 0.60}
    },
    "liquid/lfm-2.5-1.2b-thinking": {
        "latency_mean": 2400.0,
        "latency_std": 400.0,
        "empty_rate": 0.015,
        "invalid_rate": 0.03,
        "hallucination_rate": 0.04,
        "extraction_rate": 0.94,
        "pricing": {"input": 0.15, "output": 0.60},
        "accuracies": {
            "Math": 0.82,
            "Physics": 0.80,
            "Chemistry": 0.79,
            "Biology/Medicine": 0.76,
            "Computer Science/AI": 0.83,
            "Engineering": 0.78,
            "Humanities/Social Science": 0.72,
            "Other": 0.74
        },
        "reasoning": {"multi_step": 0.83, "math": 0.82, "science": 0.78, "logic": 0.81, "knowledge": 0.76}
    }
}

class MockProvider(BaseProvider):
    def __init__(self, seed: int = 42):
        self.seed = seed
        self.rand_gen = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

    async def generate(self, model: str, prompt: str, temperature: float = 0.0, max_tokens: int = 1024) -> ModelResponse:
        # Get base model ID to map profile
        base_model = model.replace(":free", "")
        profile = MODEL_PROFILES.get(base_model, MODEL_PROFILES["google/gemini-2.5-flash"])

        # Extract gold, category if embedded
        gold_val = "A"
        if "MOCK_GOLD: " in prompt:
            gold_part = prompt.split("MOCK_GOLD: ")[1].split("\n")[0].strip()
            if gold_part.endswith("]"):
                gold_part = gold_part[:-1].strip()
            gold_val = gold_part

        category = "Other"
        if "MOCK_CATEGORY: " in prompt:
            cat_part = prompt.split("MOCK_CATEGORY: ")[1].split("\n")[0].strip()
            if cat_part.endswith("]"):
                cat_part = cat_part[:-1].strip()
            category = cat_part

        # 1. Determine reliability failures (empty, invalid, or format issues)
        is_empty = self.rand_gen.random() < profile["empty_rate"]
        is_invalid = self.rand_gen.random() < profile["invalid_rate"]
        is_parsing_fail = self.rand_gen.random() < (1.0 - profile["extraction_rate"])

        if is_empty:
            return ModelResponse(
                prediction="",
                token_usage=TokenUsage(prompt_tokens=100, completion_tokens=0, total_tokens=100),
                latency_ms=max(10.0, self.np_rng.normal(profile["latency_mean"], profile["latency_std"])),
                cost_usd=0.0
            )

        # Determine accuracy based on category
        cat_acc = profile["accuracies"].get(category, 0.70)
        is_correct = self.rand_gen.random() < cat_acc

        # Generate response contents
        options = ["A", "B", "C", "D"]
        if is_correct:
            chosen_answer = gold_val
        else:
            # Pick a wrong choice
            if gold_val in options:
                wrong_opts = [o for o in options if o != gold_val]
                chosen_answer = self.rand_gen.choice(wrong_opts)
            else:
                chosen_answer = self.rand_gen.choice(options)

        # Construct raw response text
        is_thinking = "thinking" in base_model
        reasoning_trace = ""
        if is_thinking:
            # Multi-step reasoning trace simulation
            reasoning_trace = (
                "<thinking>\n"
                f"Analyzing HLE question in subject {category}.\n"
                "Checking gold option compatibility and constraints.\n"
                f"Evaluating options: A, B, C, D. Derived step-by-step logic indicates {chosen_answer} is mathematically consistent.\n"
                f"Therefore, the solution aligns with option {chosen_answer}.\n"
                "</thinking>\n"
            )
        else:
            reasoning_trace = (
                f"The question requests an expert-level response in {category}. "
                f"Based on logic, we examine the constraints. The answer should be {chosen_answer}.\n"
            )

        if is_invalid:
            prediction = f"{reasoning_trace} The answer seems to be option X, but let's go with Z."
        elif is_parsing_fail:
            prediction = f"{reasoning_trace} Just choice {chosen_answer} without standard header format."
        else:
            prediction = f"{reasoning_trace}FINAL ANSWER: {chosen_answer}"

        # Latency generation (log-normal or normal centered around mean)
        latency = self.np_rng.normal(profile["latency_mean"], profile["latency_std"])
        latency = float(max(15.0, latency))

        # Token count generation
        prompt_tokens = max(10, len(prompt) // 4)
        completion_tokens = max(5, len(prediction) // 4)
        token_usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens
        )

        # Cost calculation based on prompt and completion pricing
        pricing = profile["pricing"]
        cost_usd = (
            (prompt_tokens / 1_000_000.0) * pricing["input"] +
            (completion_tokens / 1_000_000.0) * pricing["output"]
        )

        return ModelResponse(
            prediction=prediction,
            token_usage=token_usage,
            latency_ms=latency,
            cost_usd=cost_usd
        )
