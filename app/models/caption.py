import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image

class ImageCaptioner:
    def __init__(self, model_name="Salesforce/blip-image-captioning-base"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(model_name).to(self.device)

    def generate_caption(self, image_path: str) -> str:
        """
        Takes an image path and returns a descriptive caption using BLIP.
        """
        raw_image = Image.open(image_path).convert('RGB')
        
        inputs = self.processor(raw_image, return_tensors="pt").to(self.device)
        out = self.model.generate(**inputs, max_new_tokens=50)
        
        caption = self.processor.decode(out[0], skip_special_tokens=True)
        return caption
