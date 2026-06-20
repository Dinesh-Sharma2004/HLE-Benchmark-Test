from typing import List, Dict, Any
from eval_framework.schemas.prediction import PredictionRecord
from eval_framework.evaluators import (
    ClassificationEvaluator,
    MultipleChoiceEvaluator,
    GenerativeEvaluator
)

def compute_model_metrics(predictions: List[PredictionRecord], task_type: str) -> Dict[str, Any]:
    """Routes prediction records to the appropriate task-specific evaluator."""
    if task_type == "multiple_choice":
        evaluator = MultipleChoiceEvaluator()
    elif task_type == "classification":
        evaluator = ClassificationEvaluator()
    elif task_type == "generative":
        evaluator = GenerativeEvaluator()
    else:
        evaluator = ClassificationEvaluator()
        
    return evaluator.evaluate(predictions)
