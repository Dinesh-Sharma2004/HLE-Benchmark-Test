from typing import Dict, Any, List
from sklearn.metrics import accuracy_score, confusion_matrix
from eval_framework.evaluators.base import BaseEvaluator
from eval_framework.schemas.prediction import PredictionRecord
from eval_framework.parser import clean_extracted_answer

class MultipleChoiceEvaluator(BaseEvaluator):
    def evaluate(self, predictions: List[PredictionRecord]) -> Dict[str, Any]:
        if not predictions:
            return {
                "accuracy": 0.0,
                "confusion_matrix": {},
                "labels": []
            }
        
        golds = [clean_extracted_answer(p.gold).strip().upper() for p in predictions]
        preds = [p.extracted_answer.strip().upper() for p in predictions]


        accuracy = accuracy_score(golds, preds)
        
        # Create a sorted label set restricted to standard option letters (A-Z)
        labels = sorted(list(
            set(g for g in golds if len(g) == 1 and g.isupper() and 'A' <= g <= 'Z') |
            set(p for p in preds if len(p) == 1 and p.isupper() and 'A' <= p <= 'Z')
        ))
        if not labels:
            labels = ["A", "B", "C", "D"]

        cm = confusion_matrix(golds, preds, labels=labels)

        
        # Convert confusion matrix array into a nested dict
        cm_dict = {}
        for i, gold_lbl in enumerate(labels):
            cm_dict[gold_lbl] = {}
            for j, pred_lbl in enumerate(labels):
                cm_dict[gold_lbl][pred_lbl] = int(cm[i, j])

        return {
            "accuracy": float(accuracy),
            "confusion_matrix": cm_dict,
            "labels": labels
        }
