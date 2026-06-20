import hashlib
import json
from typing import Any

def compute_string_hash(text: str) -> str:
    """Compute the SHA256 hash of a string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def compute_dict_hash(data: dict[str, Any]) -> str:
    """Compute the SHA256 hash of a dictionary by sorting keys."""
    serialized = json.dumps(data, sort_keys=True, default=str)
    return compute_string_hash(serialized)

def compute_file_hash(file_path: str) -> str:
    """Compute the SHA256 hash of a file's content."""
    sha256 = hashlib.sha256()
    try:
        with open(file_path, "rb") as f:
            while chunk := f.read(8192):
                sha256.update(chunk)
        return sha256.hexdigest()
    except FileNotFoundError:
        return "file_not_found"
