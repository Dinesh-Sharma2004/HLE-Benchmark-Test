from typing import Dict, Any, List, Optional
from eval_framework.adapters.base import BaseDatasetAdapter

class ProofWriterAdapter(BaseDatasetAdapter):
    def __init__(self, mapping: Dict[str, str], task_type: str):
        super().__init__(mapping, "classification")

    def extract_gold(self, example: Dict[str, Any]) -> str:
        # ProofWriter standard label: "True" or "False"
        gold = example.get("answer") or example.get("label")
        if isinstance(gold, bool):
            return str(gold)
        return str(gold).strip().capitalize() # "True" or "False"

    def build_prompt(self, example: Dict[str, Any], mode: str = "direct_answer") -> str:
        rules = example.get("rules") or ""
        facts = example.get("facts") or ""
        query = example.get("question") or example.get("query") or ""

        context_parts = []
        if facts:
            context_parts.append(f"Facts:\n{facts}")
        if rules:
            context_parts.append(f"Rules:\n{rules}")

        context = "\n\n".join(context_parts)

        parts = [
            "Context:",
            context,
            "",
            f"Query: {query}",
            "",
            "Is the query True or False?"
        ]
        
        prompt_body = "\n".join(parts)

        if mode == "direct_answer":
            prompt_body += "\n\nProvide only your final answer (True or False). Answer in the exact format:\nANSWER: <label>"
        elif mode == "cot":
            prompt_body += "\n\nThink step by step, explaining your reasoning. Finally, output your answer in the exact format:\nANSWER: <label>"
        elif mode == "zero_shot":
            prompt_body += "\n\nAnswer in the exact format:\nANSWER: <label>"

        gold = self.extract_gold(example)
        prompt_body += f"\n\n[MOCK_GOLD: {gold}]"
        return prompt_body
