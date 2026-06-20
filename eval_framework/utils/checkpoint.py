import os
import json
from typing import List, Tuple
from eval_framework.schemas.prediction import PredictionRecord
from eval_framework.schemas.failures import FailureRecord

class CheckpointManager:
    def __init__(self, run_dir: str):
        self.run_dir = run_dir
        self.checkpoint_path = os.path.join(run_dir, "checkpoint.json")

    def load_checkpoint(self) -> Tuple[List[PredictionRecord], List[FailureRecord]]:
        """Load predictions and failures from existing checkpoint file if it exists."""
        if not os.path.exists(self.checkpoint_path):
            return [], []
        
        try:
            with open(self.checkpoint_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            predictions = [PredictionRecord(**p) for p in data.get("predictions", [])]
            failures = [FailureRecord(**f) for f in data.get("failures", [])]
            return predictions, failures
        except Exception:
            return [], []

    def save_checkpoint(self, predictions: List[PredictionRecord], failures: List[FailureRecord]) -> None:
        """Write predictions and failures atomically to checkpoint file."""
        os.makedirs(self.run_dir, exist_ok=True)
        data = {
            "predictions": [p.model_dump() for p in predictions],
            "failures": [f.model_dump() for f in failures]
        }
        try:
            temp_path = self.checkpoint_path + ".tmp"
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            os.replace(temp_path, self.checkpoint_path)
        except Exception:
            pass
