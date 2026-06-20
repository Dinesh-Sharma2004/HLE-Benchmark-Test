import hashlib
import random
from typing import Dict, Any, List, Optional
from eval_framework.adapters.base import BaseDatasetAdapter

class GPQAAdapter(BaseDatasetAdapter):
    def __init__(self, mapping: Dict[str, str], task_type: str):
        super().__init__(mapping, "multiple_choice")
        self._correct_letters = {}

    def get_options_and_correct_label(self, example: Dict[str, Any]) -> tuple[List[str], str]:
        # Extract correct and incorrect answers from standard GPQA headers
        correct = example.get("Correct Answer") or example.get("correct_answer") or ""
        inc1 = example.get("Incorrect Answer 1") or example.get("incorrect_answer_1") or ""
        inc2 = example.get("Incorrect Answer 2") or example.get("incorrect_answer_2") or ""
        inc3 = example.get("Incorrect Answer 3") or example.get("incorrect_answer_3") or ""

        choices = [correct, inc1, inc2, inc3]
        
        # Scramble choices deterministically using the question text as MD5 seed
        question = example.get("Question") or example.get("question") or ""
        q_hash = int(hashlib.md5(question.encode("utf-8")).hexdigest(), 16)
        
        r = random.Random(q_hash)
        r.shuffle(choices)

        try:
            correct_idx = choices.index(correct)
            correct_letter = chr(65 + correct_idx)
        except ValueError:
            correct_letter = "A"

        return choices, correct_letter

    def extract_gold(self, example: Dict[str, Any]) -> str:
        question = example.get("Question") or example.get("question") or ""
        if question in self._correct_letters:
            return self._correct_letters[question]
        _, correct_letter = self.get_options_and_correct_label(example)
        self._correct_letters[question] = correct_letter
        return correct_letter

    def get_options(self, example: Dict[str, Any]) -> Optional[List[str]]:
        choices, _ = self.get_options_and_correct_label(example)
        return choices

    def build_prompt(self, example: Dict[str, Any], mode: str = "direct_answer") -> str:
        question = example.get("Question") or example.get("question") or ""
        choices, correct_letter = self.get_options_and_correct_label(example)
        self._correct_letters[question] = correct_letter

        parts = [f"Question:\n{question}", "Options:"]
        for idx, opt in enumerate(choices):
            label = chr(65 + idx)
            parts.append(f"{label}) {opt}")
        
        prompt_body = "\n".join(parts)

        if mode == "direct_answer":
            prompt_body += "\n\nProvide only your final answer letter (e.g., A, B, C, or D). Answer in the exact format:\nANSWER: <label>"
        elif mode == "cot":
            prompt_body += "\n\nThink step by step, explaining your reasoning. Finally, output your answer in the exact format:\nANSWER: <label>"
        elif mode == "zero_shot":
            prompt_body += "\n\nAnswer in the exact format:\nANSWER: <label>"

        prompt_body += f"\n\n[MOCK_GOLD: {correct_letter}]"
        return prompt_body
