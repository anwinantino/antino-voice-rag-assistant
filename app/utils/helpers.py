from typing import TypedDict, Optional, Dict

class GraphState(TypedDict):
    input_audio_path: Optional[str]
    query: Optional[str]
    query_type: Optional[str] # text, image, table
    context: Optional[str]
    top_score: Optional[float]
    response: Optional[str]
    output_audio_path: Optional[str]
    error: Optional[str]

class IngestionTracker:
    def __init__(self):
        self.tasks: Dict[str, int] = {} # task_id -> progress (0-100)

    def set_progress(self, task_id: str, progress: int):
        self.tasks[task_id] = progress

    def get_progress(self, task_id: str) -> int:
        return self.tasks.get(task_id, 0)

    def remove_task(self, task_id: str):
        if task_id in self.tasks:
            del self.tasks[task_id]

ingestion_tracker = IngestionTracker()
