from pydantic import BaseModel

class FailureRecord(BaseModel):
    question_id: str
    model: str
    error_type: str
    error_message: str
    timestamp: str
