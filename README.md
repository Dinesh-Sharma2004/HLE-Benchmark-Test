# LLM Evaluation Framework

A research-grade Python framework designed for running reproducible, scalable, and audit-ready evaluations comparing multiple Large Language Models (LLMs) on benchmark datasets (such as cais/hle, GPQA, FOLIO, ProofWriter, etc.).

## Key Features

- **YAML-driven configuration**: Define everything from models to dataset mappings and prompt templates in a single configuration file.
- **Provider Abstraction**: Interoperable provider architecture supporting both `OpenRouter` models and offline `Mock` simulation for testing.
- **Async Concurrency & Rate Limiting**: Built-in async queue producer-consumer execution with adaptive scheduling based on standard HTTP headers.
- **Pydantic Validation**: Robust, schema-enforced output tracking preventing malformed logs or prediction exports.
- **Robust Answer Parser**: A multi-stage extraction pipeline normalization to map noisy LLM outputs back to label domains.
- **Run Registry & Checkpointing**: Keeps records of all past evaluations inside non-overwriting run timestamp folders, automatically saving checkpoints to resume from network or API failure.
- **Local Prompt Cache**: Avoids duplicate API calls by caching responses locally by prompt hash.
- **Research Statistics**: McNemar's test (with binomial fallback), Wilcoxon Signed-Rank test, and 95% bootstrap confidence intervals.
- **Visualizations**: Automatic generation of High-DPI accuracy bar charts, confusion matrices, and category-level radar charts.
- **LaTeX Tables**: Automatic export of publication-ready LaTeX tables for papers.

---

## Directory Structure

```
e:\Benchmark_Testing\
│
├── evaluate.py               # Main CLI entry point
├── requirements.txt          # Python dependencies
├── README.md                 # System documentation
│
├── configs/                  # Directory for configuration files
│   └── hle.yaml              # Benchmark configuration file
│
├── cache/                    # Prompt-level local cache directory
│
├── results/                  # Registry for runs
│   └── run_<timestamp>_<config_name>/
│       ├── raw_predictions.json
│       ├── failures.json
│       ├── checkpoint.json
│       ├── metrics.csv
│       ├── leaderboard.csv
│       ├── paper_tables/
│       ├── figures/
│       └── final_report.md
│
└── eval_framework/           # Framework modules
```

---

## Setup & Ingest

1. **Setup Virtual Environment & Install Dependencies**:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Configure OpenRouter API Key**:
   ```bash
   set OPENROUTER_API_KEY=your_key_here
   ```

---

## Configuration (`configs/hle.yaml`)

Define your experiment configuration:

```yaml
experiment_name: hle_benchmark

dataset:
  hf_dataset: cais/hle
  split: test
  task_type: multiple_choice  # multiple_choice, classification, generative

mapping:
  question_field: question
  answer_field: answer
  options_field: options
  context_field: null

models:
  - google/gemini-2.5-flash
  - openai/gpt-oss-120b
  - qwen/qwen3-next-80b-a3b-instruct
  - meta-llama/llama-3.3-70b-instruct
  - nvidia/nemotron-nano-9b-v2
  - liquid/lfm2.5-1.2b-thinking

inference:
  concurrency: 5
  retries: 5
  temperature: 0.0
  max_tokens: 1024
  seed: 42
  top_p: 1.0

prompting:
  mode: direct_answer  # direct_answer, cot, zero_shot
  template_version: v1

checkpoint_every: 10
```

---

## CLI Invocations

Run benchmark evaluation:
```bash
python evaluate.py --config configs/hle.yaml
```

Resume an interrupted evaluation run:
```bash
python evaluate.py --config configs/hle.yaml --resume
```

Run test suite offline using Mock API simulation:
```bash
python evaluate.py --config configs/hle.yaml --provider mock
```

Verify framework codebase:
```bash
python -m unittest tests/test_pipeline.py
```
