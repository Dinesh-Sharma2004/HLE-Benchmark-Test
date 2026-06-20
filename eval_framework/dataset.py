import os
import json
import pandas as pd
from typing import List, Dict, Any
from datasets import load_dataset as hf_load_dataset
from eval_framework.config import DatasetConfig

# Automatically load environment variables from Windows Registry if they are stale in the shell session
if os.name == "nt":
    try:
        import winreg
        for name in ["HF_TOKEN", "OPENROUTER_API_KEY"]:
            if name not in os.environ:
                for hive, path in [
                    (winreg.HKEY_CURRENT_USER, "Environment"),
                    (winreg.HKEY_LOCAL_MACHINE, r"System\CurrentControlSet\Control\Session Manager\Environment")
                ]:
                    try:
                        with winreg.OpenKey(hive, path, 0, winreg.KEY_READ) as key:
                            val, _ = winreg.QueryValueEx(key, name)
                            if val:
                                os.environ[name] = str(val)
                                break
                    except Exception:
                        continue
    except ImportError:
        pass


def load_dataset_records(config: DatasetConfig) -> List[Dict[str, Any]]:
    """Loads dataset from local file or Hugging Face datasets library."""
    if config.hf_dataset:
        try:
            dataset = hf_load_dataset(config.hf_dataset, split=config.split)
            return [dict(row) for row in dataset]
        except Exception as e:
            raise RuntimeError(f"Failed to load HF dataset '{config.hf_dataset}': {e}")
            
    if not config.path:
        raise ValueError("Neither hf_dataset nor path is specified in dataset config.")
        
    if not os.path.exists(config.path):
        raise FileNotFoundError(f"Dataset file not found at: {config.path}")
        
    ext = os.path.splitext(config.path)[1].lower()
    
    if ext == ".csv":
        df = pd.read_csv(config.path)
        df = df.where(pd.notnull(df), None)
        return df.to_dict(orient="records")
        
    elif ext == ".jsonl":
        records = []
        with open(config.path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        return records
        
    elif ext == ".json":
        with open(config.path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        elif isinstance(data, dict):
            for key in ["data", "records", "examples"]:
                if key in data and isinstance(data[key], list):
                    return data[key]
            return [data]
        else:
            raise ValueError("Unsupported JSON format: top-level must be list or object.")
            
    else:
        raise ValueError(f"Unsupported file format: {ext}. Supported formats are JSON, JSONL, and CSV.")
