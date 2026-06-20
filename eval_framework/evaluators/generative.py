import re
from typing import Dict, Any, List
import numpy as np
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from eval_framework.evaluators.base import BaseEvaluator
from eval_framework.schemas.prediction import PredictionRecord

def simple_tokenize(text: str) -> List[str]:
    """Tokenize a string into alphanumeric word tokens (lowercase)."""
    return re.findall(r'\b\w+\b', text.lower())

def normalize_text(text: str) -> str:
    """Normalize text by lowecasing, stripping whitespace, and collapsing extra spaces."""
    text = text.lower().strip()
    text = re.sub(r'\s+', ' ', text)
    return text

class GenerativeEvaluator(BaseEvaluator):
    def __init__(self):
        self.scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=False)
        self.smoothing = SmoothingFunction().method1

    def evaluate(self, predictions: List[PredictionRecord]) -> Dict[str, Any]:
        if not predictions:
            return {
                "exact_match": 0.0,
                "bleu": 0.0,
                "rouge_l": 0.0
            }

        em_list = []
        bleu_list = []
        rouge_list = []

        for p in predictions:
            gold_norm = normalize_text(p.gold)
            pred_norm = normalize_text(p.extracted_answer)

            # Exact Match
            em = 1.0 if gold_norm == pred_norm else 0.0
            em_list.append(em)

            # BLEU
            gold_tokens = simple_tokenize(p.gold)
            pred_tokens = simple_tokenize(p.extracted_answer)
            
            if not gold_tokens or not pred_tokens:
                bleu = 0.0
            else:
                bleu = sentence_bleu([gold_tokens], pred_tokens, smoothing_function=self.smoothing)
            bleu_list.append(bleu)

            # ROUGE-L
            rouge_scores = self.scorer.score(p.gold, p.extracted_answer)
            rouge_l = rouge_scores['rougeL'].fmeasure
            rouge_list.append(rouge_l)

        return {
            "exact_match": float(np.mean(em_list)),
            "bleu": float(np.mean(bleu_list)),
            "rouge_l": float(np.mean(rouge_list))
        }
