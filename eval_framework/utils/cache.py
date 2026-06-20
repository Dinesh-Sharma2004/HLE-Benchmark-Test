import os
import json
from typing import Optional
from eval_framework.schemas.response import ModelResponse
from eval_framework.utils.hashing import compute_string_hash

class PromptCache:
    def __init__(self, cache_dir: str = "cache"):
        self.cache_dir = cache_dir

    def _get_cache_path(self, model: str, prompt: str) -> str:
        model_safe = model.replace("/", "_").replace("\\", "_").replace(":", "_")
        prompt_hash = compute_string_hash(prompt)
        return os.path.join(self.cache_dir, model_safe, f"{prompt_hash}.json")


    def get(self, model: str, prompt: str) -> Optional[ModelResponse]:
        path = self._get_cache_path(model, prompt)
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                return ModelResponse(**data)
            except Exception:
                return None
        return None

    def set(self, model: str, prompt: str, response: ModelResponse) -> None:
        path = self._get_cache_path(model, prompt)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(response.model_dump(), f, indent=2, ensure_ascii=False)
        except Exception:
            pass
