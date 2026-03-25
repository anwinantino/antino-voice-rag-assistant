import os
from faster_whisper import WhisperModel

class STTModel:
    def __init__(self, model_size="base"):
        self.device = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"
        compute_type = "float16" if self.device == "cuda" else "int8"
        self.model = WhisperModel(model_size_or_path=model_size, device=self.device, compute_type=compute_type)

    def speech_to_text(self, audio_path: str, confidence_threshold: float = 0.5) -> str:
        """
        Converts audio to text using Whisper. Filters out low-confidence speech segments.
        """
        segments, info = self.model.transcribe(
            audio_path,
            beam_size=5,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500)
        )
        
        valid_texts = []
        for segment in segments:
            # no_speech_prob represents probability of no speech; hence 1 - no_speech_prob is confidence
            confidence = 1 - segment.no_speech_prob
            if confidence >= confidence_threshold:
                valid_texts.append(segment.text)
                
        text = " ".join(valid_texts).strip()
        return text
