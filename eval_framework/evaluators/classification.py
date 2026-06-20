from typing import Dict, Any, List
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from eval_framework.evaluators.base import BaseEvaluator
from eval_framework.schemas.prediction import PredictionRecord
from eval_framework.parser import clean_extracted_answer

class ClassificationEvaluator(BaseEvaluator):
    def evaluate(self, predictions: List[PredictionRecord]) -> Dict[str, Any]:
        if not predictions:
            return {
                "accuracy": 0.0,
                "macro_f1": 0.0,
                "micro_f1": 0.0,
                "macro_precision": 0.0,
                "micro_precision": 0.0,
                "macro_recall": 0.0,
                "micro_recall": 0.0,
            }
        
        golds = [clean_extracted_answer(p.gold).strip().lower() for p in predictions]
        preds = [p.extracted_answer.strip().lower() for p in predictions]


        accuracy = accuracy_score(golds, preds)
        
        macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(
            golds, preds, average="macro", zero_division=0
        )
        micro_prec, micro_rec, micro_f1, _ = precision_recall_fscore_support(
            golds, preds, average="micro", zero_division=0
        )

        return {
            "accuracy": float(accuracy),
            "macro_f1": float(macro_f1),
            "micro_f1": float(micro_f1),
            "macro_precision": float(macro_prec),
            "micro_precision": float(micro_prec),
            "macro_recall": float(macro_rec),
            "micro_recall": float(micro_rec),
        }
