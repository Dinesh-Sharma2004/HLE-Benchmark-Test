from abc import ABC
from typing import Dict, Any, List, Optional

class BaseDatasetAdapter(ABC):
    def __init__(self, mapping: Dict[str, str], task_type: str):
        self.mapping = mapping
        self.task_type = task_type
        self.question_field = mapping.get("question_field", "question")
        self.options_field = mapping.get("options_field", "options")
        self.answer_field = mapping.get("answer_field", "answer")
        self.context_field = mapping.get("context_field", "context")

    def get_question_id(self, example: Dict[str, Any], index: int) -> str:
        """Determines a unique question ID for the record."""
        for id_key in ["id", "question_id", "uid", "index", "key"]:
            if id_key in example and example[id_key] is not None:
                return str(example[id_key])
        return f"ex_{index}"

    def extract_gold(self, example: Dict[str, Any]) -> str:
        """Extracts the reference answer from the dataset example."""
        val = example.get(self.answer_field, "")
        if val is None:
            return ""
        return str(val).strip()

    def get_options(self, example: Dict[str, Any]) -> Optional[List[str]]:
        """Extracts options list from the example."""
        if not self.options_field:
            return None
        opts = example.get(self.options_field)
        if not opts:
            return None
        if isinstance(opts, list):
            return [str(o) for o in opts]
        if isinstance(opts, dict):
            # Dict choices like {"A": "Text", "B": "Text"}
            sorted_keys = sorted(opts.keys())
            return [f"{k}: {opts[k]}" for k in sorted_keys]
        return None

    def get_task_type(self, example: Dict[str, Any]) -> str:
        """Determines the specific task type for this example based on choices."""
        options = self.get_options(example)
        if options and len(options) > 0:
            return "multiple_choice"
        return self.task_type

    def build_prompt(self, example: Dict[str, Any], mode: str = "direct_answer") -> str:
        """Constructs the prompt with context, question, options, and target format tags."""
        question = example.get(self.question_field, "")
        context = example.get(self.context_field) if self.context_field else None
        options = self.get_options(example)

        parts = []
        if mode == "direct_answer":
            instructions = """Solve the problem carefully.

Return ONLY:
FINAL ANSWER: <answer>

Do not provide explanations.
Do not provide reasoning.
Do not provide multiple answers."""
            parts.append(instructions)
            parts.append("")

        if context:
            parts.append(f"Context:\n{context}\n")
        
        parts.append(f"Question:\n{question}")
        
        if options and self.task_type == "multiple_choice":
            parts.append("\nAnswer Choices:")
            for idx, opt in enumerate(options):
                label = chr(65 + idx) # A, B, C...
                if len(opt) >= 2 and opt[0].isalpha() and opt[1] in [")", ".", ":"]:
                    parts.append(opt)
                else:
                    parts.append(f"{label}. {opt}")
        
        prompt_body = "\n".join(parts)

        if mode == "direct_answer":
            prompt_body += "\n\nProvide only your final answer directly. Answer in the exact format:\nFINAL ANSWER: <answer>"
        elif mode == "cot":
            prompt_body += "\n\nThink step by step, explaining your reasoning. Finally, output your answer in the exact format:\nFINAL ANSWER: <answer>"
        elif mode == "zero_shot":
            prompt_body += "\n\nAnswer in the exact format:\nFINAL ANSWER: <answer>"

        return prompt_body

