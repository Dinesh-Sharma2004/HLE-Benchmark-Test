from pydantic import BaseModel
from eval_framework.schemas.response import TokenUsage

class PredictionRecord(BaseModel):
    question_id: str
    model: str
    prediction: str
    extracted_answer: str
    gold: str
    correct: bool
    latency_ms: float
    token_usage: TokenUsage
    cost_usd: float = 0.0
    
    # Auditor fields
    exact_match: bool
    extraction_failure: bool
    formatting_success: bool
