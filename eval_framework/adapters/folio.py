from typing import Dict, Any, List, Optional
from eval_framework.adapters.base import BaseDatasetAdapter

class FolioAdapter(BaseDatasetAdapter):
    def __init__(self, mapping: Dict[str, str], task_type: str):
        super().__init__(mapping, "classification")

    def extract_gold(self, example: Dict[str, Any]) -> str:
        # FOLIO standard labels: "entailment", "contradiction", "neutral"
        gold = example.get("label") or example.get("gold") or ""
        return str(gold).strip().lower()

    def build_prompt(self, example: Dict[str, Any], mode: str = "direct_answer") -> str:
        # Premises can be a list or a single string block
        premises_raw = example.get("premises") or example.get("context") or ""
        if isinstance(premises_raw, list):
            premises = "\n".join(f"- {p}" for p in premises_raw)
        else:
            premises = str(premises_raw)

        conclusion = example.get("conclusion") or example.get("question") or ""

        parts = [
            "Context:",
            premises,
            "",
            f"Conclusion to evaluate:\n{conclusion}",
            "",
            "Choose from: entailment, contradiction, neutral"
        ]
        
        prompt_body = "\n".join(parts)

        if mode == "direct_answer":
            prompt_body += "\n\nProvide only your final classification label (entailment, contradiction, or neutral). Answer in the exact format:\nANSWER: <label>"
        elif mode == "cot":
            prompt_body += "\n\nThink step by step, explaining your reasoning. Finally, output your answer in the exact format:\nANSWER: <label>"
        elif mode == "zero_shot":
            prompt_body += "\n\nAnswer in the exact format:\nANSWER: <label>"

        gold = self.extract_gold(example)
        prompt_body += f"\n\n[MOCK_GOLD: {gold}]"
        return prompt_body
