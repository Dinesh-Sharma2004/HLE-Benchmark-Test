from pydantic import BaseModel

class BenchmarkInfo(BaseModel):
    benchmark_name: str
    task_type: str
    num_examples: int
    answer_space: list[str] | None = None

class ExperimentMetadata(BaseModel):
    timestamp: str
    git_commit: str | None = None
    dataset_hash: str
    config_hash: str
    prompt_version: str
    prompt_hash: str
    python_version: str
    models: list[str]
    seed: int
    temperature: float
    top_p: float
    benchmark_info: BenchmarkInfo
