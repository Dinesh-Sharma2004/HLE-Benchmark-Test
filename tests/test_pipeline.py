import os
import json
import unittest
import shutil
import tempfile
import asyncio

# Ensure root workspace is in sys.path
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluate import run_evaluation, load_config

class TestEvaluationPipeline(unittest.TestCase):
    def setUp(self):
        # Create temp folder for test
        self.temp_dir = tempfile.mkdtemp()
        
        # 1. Create a dummy multiple-choice dataset file
        self.mc_dataset_path = os.path.join(self.temp_dir, "mc_data.jsonl")
        self.mc_data = [
            {
                "id": "q1",
                "question": "What is the capital of France?",
                "options": ["London", "Paris", "Berlin", "Rome"],
                "answer": "B",
                "category": "Geography"
            },
            {
                "id": "q2",
                "question": "What is 2 + 2?",
                "options": ["3", "4", "5", "6"],
                "answer": "B",
                "category": "Math"
            },
            {
                "id": "q3",
                "question": "Which planet is known as the Red Planet?",
                "options": ["Mars", "Venus", "Jupiter", "Mercury"],
                "answer": "A",
                "category": "Science"
            },
            {
                "id": "q4",
                "question": "What is the capital of Japan?",
                "options": ["Seoul", "Beijing", "Tokyo", "Bangkok"],
                "answer": "C",
                "category": "Geography"
            },
            {
                "id": "q5",
                "question": "Who wrote Hamlet?",
                "options": ["Shakespeare", "Dickens", "Hemingway", "Austen"],
                "answer": "A",
                "category": "Literature"
            }
        ]
        with open(self.mc_dataset_path, "w", encoding="utf-8") as f:
            for row in self.mc_data:
                f.write(json.dumps(row) + "\n")

        # 3. Create classification dataset file
        self.class_dataset_path = os.path.join(self.temp_dir, "class_data.json")
        self.class_data = [
            {"id": "c1", "text": "I love this product!", "label": "entailment", "category": "sentiment"},
            {"id": "c2", "text": "This is horrible.", "label": "contradiction", "category": "sentiment"},
            {"id": "c3", "text": "It is cloudy today.", "label": "neutral", "category": "weather"},
            {"id": "c4", "text": "I highly recommend it.", "label": "entailment", "category": "sentiment"},
            {"id": "c5", "text": "It didn't work at all.", "label": "contradiction", "category": "sentiment"}
        ]
        with open(self.class_dataset_path, "w", encoding="utf-8") as f:
            json.dump(self.class_data, f)

        # 4. Create config yaml
        self.config_path = os.path.join(self.temp_dir, "test_config.yaml")
        mc_path_fixed = self.mc_dataset_path.replace('\\', '/')
        self.config_content = f"""
experiment_name: test_run

dataset:
  path: {mc_path_fixed}
  task_type: multiple_choice

mapping:
  question_field: question
  answer_field: answer
  options_field: options
  context_field: null

models:
  - google/gemini-2.5-flash
  - meta-llama/llama-3.3-70b-instruct
  - nvidia/nemotron-nano-9b-v2

inference:
  concurrency: 2
  retries: 2
  temperature: 0.0
  max_tokens: 256
  seed: 42
  top_p: 1.0

prompting:
  mode: direct_answer
  template_version: v1

checkpoint_every: 2
"""
        with open(self.config_path, "w", encoding="utf-8") as f:
            f.write(self.config_content)

    def tearDown(self):
        # Remove temp folder
        shutil.rmtree(self.temp_dir)

    def test_pipeline_mc(self):
        # Load and run evaluation with mock provider
        config = load_config(self.config_path)
        
        asyncio.run(
            run_evaluation(
                config=config,
                provider_type="mock",
                resume=False,
                output_override=os.path.join(self.temp_dir, "results")
            )
        )
        
        # Verify run output directories and files
        results_dir = os.path.join(self.temp_dir, "results")
        self.assertTrue(os.path.exists(results_dir))
        
        run_folders = [f for f in os.listdir(results_dir) if f.startswith("run_")]
        self.assertTrue(any("test_run" in f for f in run_folders))
        
        run_path = os.path.join(results_dir, [f for f in run_folders if "test_run" in f][0])
        
        # Raw predictions
        self.assertTrue(os.path.exists(os.path.join(run_path, "raw_predictions.json")))
        with open(os.path.join(run_path, "raw_predictions.json"), "r") as f:
            raw_preds = json.load(f)
        self.assertEqual(len(raw_preds), 15)
        
        # Failures
        self.assertTrue(os.path.exists(os.path.join(run_path, "failures.json")))
        
        # Leaderboard CSV
        self.assertTrue(os.path.exists(os.path.join(run_path, "leaderboard.csv")))
        
        # LaTeX tables
        self.assertTrue(os.path.exists(os.path.join(run_path, "paper_tables", "leaderboard.tex")))
        self.assertTrue(os.path.exists(os.path.join(run_path, "paper_tables", "cost_efficiency.tex")))
        self.assertTrue(os.path.exists(os.path.join(run_path, "paper_tables", "significance.tex")))
        
        # Visualizations
        self.assertTrue(os.path.exists(os.path.join(run_path, "figures", "accuracy_bar_chart.png")))
        self.assertTrue(os.path.exists(os.path.join(run_path, "figures", "model_ranking_plot.png")))
        self.assertTrue(os.path.exists(os.path.join(run_path, "figures", "radar_chart.png")))
        
        # Confusion Matrices
        self.assertTrue(os.path.exists(os.path.join(run_path, "confusion_matrices", "cm_google_gemini-2.5-flash.png")))
        
        # Report
        self.assertTrue(os.path.exists(os.path.join(run_path, "final_report.md")))

    def test_pipeline_classification(self):
        # Create a dummy classification dataset config
        self.class_config_path = os.path.join(self.temp_dir, "test_class_config.yaml")
        class_path_fixed = self.class_dataset_path.replace('\\', '/')
        class_config_content = f"""
experiment_name: test_class_run

dataset:
  path: {class_path_fixed}
  task_type: classification

mapping:
  question_field: text
  answer_field: label
  options_field: null
  context_field: null

models:
  - google/gemini-2.5-flash
  - meta-llama/llama-3.3-70b-instruct

inference:
  concurrency: 2
  retries: 2
  temperature: 0.0
  max_tokens: 128
  seed: 42
  top_p: 1.0

prompting:
  mode: direct_answer
  template_version: v1

checkpoint_every: 2
"""
        with open(self.class_config_path, "w", encoding="utf-8") as f:
            f.write(class_config_content)
            
        config = load_config(self.class_config_path)
        asyncio.run(
            run_evaluation(
                config=config,
                provider_type="mock",
                resume=False,
                output_override=os.path.join(self.temp_dir, "results")
            )
        )
        
        results_dir = os.path.join(self.temp_dir, "results")
        run_folders = [f for f in os.listdir(results_dir) if f.startswith("run_") and "test_class_run" in f]
        self.assertEqual(len(run_folders), 1)
        run_path = os.path.join(results_dir, run_folders[0])
        
        self.assertTrue(os.path.exists(os.path.join(run_path, "raw_predictions.json")))
        with open(os.path.join(run_path, "raw_predictions.json"), "r") as f:
            raw_preds = json.load(f)
        # 5 examples * 2 models = 10 predictions
        self.assertEqual(len(raw_preds), 10)

    def test_pipeline_generative(self):
        # Create a dummy generative dataset file
        self.gen_dataset_path = os.path.join(self.temp_dir, "gen_data.jsonl")
        gen_data = [
            {"id": "g1", "question": "Translate: hello", "answer": "bonjour", "category": "translation"},
            {"id": "g2", "question": "Translate: world", "answer": "monde", "category": "translation"},
            {"id": "g3", "question": "Translate: cat", "answer": "chat", "category": "translation"},
        ]
        with open(self.gen_dataset_path, "w", encoding="utf-8") as f:
            for row in gen_data:
                f.write(json.dumps(row) + "\n")

        self.gen_config_path = os.path.join(self.temp_dir, "test_gen_config.yaml")
        gen_path_fixed = self.gen_dataset_path.replace('\\', '/')
        gen_config_content = f"""
experiment_name: test_gen_run

dataset:
  path: {gen_path_fixed}
  task_type: generative

mapping:
  question_field: question
  answer_field: answer
  options_field: null
  context_field: null

models:
  - google/gemini-2.5-flash
  - meta-llama/llama-3.3-70b-instruct

inference:
  concurrency: 2
  retries: 2
  temperature: 0.0
  max_tokens: 128
  seed: 42
  top_p: 1.0

prompting:
  mode: direct_answer
  template_version: v1

checkpoint_every: 2
"""
        with open(self.gen_config_path, "w", encoding="utf-8") as f:
            f.write(gen_config_content)
            
        config = load_config(self.gen_config_path)
        asyncio.run(
            run_evaluation(
                config=config,
                provider_type="mock",
                resume=False,
                output_override=os.path.join(self.temp_dir, "results")
            )
        )
        
        results_dir = os.path.join(self.temp_dir, "results")
        run_folders = [f for f in os.listdir(results_dir) if f.startswith("run_") and "test_gen_run" in f]
        self.assertEqual(len(run_folders), 1)
        run_path = os.path.join(results_dir, run_folders[0])
        
        self.assertTrue(os.path.exists(os.path.join(run_path, "raw_predictions.json")))
        with open(os.path.join(run_path, "raw_predictions.json"), "r") as f:
            raw_preds = json.load(f)
        # 3 examples * 2 models = 6 predictions
        self.assertEqual(len(raw_preds), 6)

if __name__ == "__main__":
    unittest.main()

