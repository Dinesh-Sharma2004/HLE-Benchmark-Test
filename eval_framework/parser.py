import re
from typing import Optional, List

def clean_extracted_answer(ans: str) -> str:
    """Removes outer formatting tags, markdown styles, and padding quotes/brackets."""
    if not ans:
        return ""
    ans = ans.strip()
    
    # Remove markdown code block markers
    ans = re.sub(r'^```[a-zA-Z]*\n', '', ans)
    ans = re.sub(r'\n```$', '', ans)
    ans = ans.strip()
    
    # Strip matching outer quotes
    for q in ['"', "'", '`']:
        if ans.startswith(q) and ans.endswith(q):
            ans = ans[1:-1].strip()
            
    # Strip matching square brackets
    if ans.startswith('[') and ans.endswith(']'):
        ans = ans[1:-1].strip()
        
    # Strip matching parentheses only if they wrap a single choice letter (e.g. "(A)")
    if ans.startswith('(') and ans.endswith(')') and len(ans) <= 3:
        ans = ans[1:-1].strip()
        
    return ans

def normalize_answer(ans: str) -> str:
    """Standardizes capitalization, whitespace, and punctuation for exact matching."""
    if not ans:
        return ""
    # Lowercase
    ans = ans.strip().lower()
    # Normalize whitespace: replace multiple spaces with single space
    ans = re.sub(r'\s+', ' ', ans)
    # Strip standard trailing/leading punctuation
    ans = ans.strip('.,!?;:"\'`()[]{}')
    return ans

def extract_answer(raw_prediction: str, task_type: str, options: Optional[List[str]] = None) -> str:
    """Robust extraction of answers from raw predictions using strict auditor ordering."""
    if not raw_prediction or len(raw_prediction.strip()) == 0:
        return "extraction_failure"

    patterns = [
        r"\\boxed\{([^}]*)\}",
        r"FINAL_ANSWER:\s*(.+)",
        r"FINAL ANSWER:\s*(.+)",
        r"Answer:\s*(.+)"
    ]

    extracted = None
    for pattern in patterns:
        matches = re.findall(pattern, raw_prediction)
        if matches:
            extracted = matches[-1].strip()
            break

    # Fallback: Last explicit answer candidate
    if not extracted:
        # Extract the last line or short sentence if no tags are matched
        lines = [line.strip() for line in raw_prediction.strip().split("\n") if line.strip()]
        if lines:
            last_line = lines[-1]
            if len(lines) == 1 or len(last_line) < 50:
                extracted = last_line
            else:
                extracted = "extraction_failure"
        else:
            extracted = "extraction_failure"

    # Normalize extracted answer
    if extracted != "extraction_failure":
        extracted = clean_extracted_answer(extracted)
        if not extracted or len(extracted.strip()) == 0:
            extracted = "extraction_failure"

    return extracted
