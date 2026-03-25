from gtts import gTTS
import os

class TTSModel:
    def __init__(self, model_name="vctk"):
        # Fallback to gTTS since Coqui TTS encounters build issues on newer Python Windows envs
        pass

    def text_to_speech(self, text: str, output_path: str) -> str:
        """
        Converts text to an audio voice stream (saved to output_path).
        """
        tts = gTTS(text=text, lang='en', slow=False)
        tts.save(output_path)
        return output_path
