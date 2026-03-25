from app.utils.helpers import GraphState
from app.models.whisper import STTModel
import os

stt_model = STTModel()

def input_node(state: GraphState) -> GraphState:
    """Converts audio to text using Whisper."""
    print("---INPUT AGENT---")
    audio_path = state.get("input_audio_path")
    
    # If starting from a text query directly
    if not audio_path and state.get("query"):
        return state
        
    if not audio_path or not os.path.exists(audio_path):
        state["error"] = "Audio file not found or path is empty."
        return state
        
    try:
        query_text = stt_model.speech_to_text(audio_path)
        if not query_text:
            state["error"] = "Whisper could not transcribe any confident speech."
        state["query"] = query_text
    except Exception as e:
        state["error"] = f"STT failed: {str(e)}"
        
    return state
