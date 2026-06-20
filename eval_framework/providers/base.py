from abc import ABC, abstractmethod
from eval_framework.schemas.response import ModelResponse

class BaseProvider(ABC):
    @abstractmethod
    async def generate(self, model: str, prompt: str, temperature: float, max_tokens: int) -> ModelResponse:
        """Asynchronously query the model with the given prompt and return a ModelResponse."""
        pass
