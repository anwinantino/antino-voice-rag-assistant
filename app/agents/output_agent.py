from app.utils.helpers import GraphState
from app.models.tts import TTSModel
import uuid
import os

tts_model = TTSModel()

def output_node(state: GraphState) -> GraphState:
    """Converts the text response back into an audio stream using Coqui TTS."""
    print("---OUTPUT AGENT---")
    
    response = state.get("response")
    if not response and state.get("error"):
        response = state.get("error")
    if not response:
        response = "I don't have that information."
    
    output_dir = "app/assets"
    os.makedirs(output_dir, exist_ok=True)
    out_filename = f"response_{uuid.uuid4().hex}.wav"
    out_path = os.path.join(output_dir, out_filename)
    
    try:
        tts_model.text_to_speech(text=response, output_path=out_path)
        state["output_audio_path"] = out_path
    except Exception as e:
        print(f"TTS Error: {e}")
        state["error"] = "Failed to generate audio response."
        
    return state
