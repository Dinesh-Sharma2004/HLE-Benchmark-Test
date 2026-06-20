import yaml
from typing import Dict, Any, List, Optional
from pydantic import BaseModel

class DatasetConfig(BaseModel):
    path: Optional[str] = None
    hf_dataset: Optional[str] = None
    split: str = "test"
    task_type: str = "multiple_choice"  # multiple_choice, classification, generative

class MappingConfig(BaseModel):
    question_field: str = "question"
    answer_field: str = "answer"
    options_field: Optional[str] = None
    context_field: Optional[str] = None

class InferenceConfig(BaseModel):
    concurrency: int = 5
    retries: int = 5
    temperature: float = 0.0
    max_tokens: int = 1024
    seed: int = 42
    top_p: float = 1.0

class PromptingConfig(BaseModel):
    mode: str = "direct_answer"  # direct_answer, cot, zero_shot
    template_version: str = "v1"

class EvaluationConfig(BaseModel):
    experiment_name: str
    dataset: DatasetConfig
    mapping: MappingConfig
    models: List[str]
    inference: InferenceConfig
    prompting: PromptingConfig
    checkpoint_every: int = 50

def load_config(config_path: str) -> EvaluationConfig:
    """Load and validate evaluation configuration from YAML file."""
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return EvaluationConfig(**data)
