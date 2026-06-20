from abc import ABC, abstractmethod
from typing import Dict, Any, List
from eval_framework.schemas.prediction import PredictionRecord

class BaseEvaluator(ABC):
    @abstractmethod
    def evaluate(self, predictions: List[PredictionRecord]) -> Dict[str, Any]:
        """Compute task-specific evaluation metrics over a list of prediction records."""
        pass
