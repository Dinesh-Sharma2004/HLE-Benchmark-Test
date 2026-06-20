from pydantic import BaseModel

class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

class ModelResponse(BaseModel):
    prediction: str
    token_usage: TokenUsage
    latency_ms: float
    cost_usd: float = 0.0
