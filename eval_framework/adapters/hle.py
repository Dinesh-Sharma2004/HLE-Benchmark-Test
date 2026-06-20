from typing import Dict, Any, List, Optional
from eval_framework.adapters.base import BaseDatasetAdapter

class HLEAdapter(BaseDatasetAdapter):
    def __init__(self, mapping: Dict[str, str], task_type: str):
        super().__init__(mapping, task_type)

    def build_prompt(self, example: Dict[str, Any], mode: str = "direct_answer") -> str:
        # HLE contains multiple task types in one dataset. We dynamically inspect if there are options.
        orig_task = self.task_type
        
        # Determine if multiple choice dynamically
        has_options = False
        options = self.get_options(example)
        if options and len(options) > 0:
            has_options = True
            self.task_type = "multiple_choice"
        else:
            self.task_type = "generative"

        prompt = super().build_prompt(example, mode)
        
        # Restore task type
        self.task_type = orig_task
        return prompt
