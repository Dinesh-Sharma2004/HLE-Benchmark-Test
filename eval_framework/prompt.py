from eval_framework.utils.hashing import compute_string_hash

class PromptManager:
    def __init__(self, version: str = "v1"):
        self.version = version

    def get_prompt_metadata(self, adapter_name: str, mode: str) -> dict[str, str]:
        """Generate metadata tracking prompt versions and hashes for auditability."""
        prompt_desc = f"Adapter: {adapter_name}, Mode: {mode}, Version: {self.version}"
        prompt_hash = compute_string_hash(prompt_desc)
        return {
            "prompt_version": self.version,
            "prompt_hash": prompt_hash
        }
