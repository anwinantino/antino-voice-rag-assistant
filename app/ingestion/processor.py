import pandas as pd
from io import StringIO
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.models.caption import ImageCaptioner
from pypdf import PdfReader
import requests
import tempfile
import os

class DataProcessor:
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        self.captioner = ImageCaptioner()

    def process_text(self, text: str) -> list[str]:
        # Clean text
        clean_text = " ".join(text.split())
        return self.text_splitter.split_text(clean_text)

    def process_image(self, image_url: str) -> str:
        """
        Downloads the image temporarily and generates a caption using BLIP.
        Skips SVGs and other non-raster formats.
        """
        try:
            if not image_url.startswith('http'):
                return ""
                
            # Basic extension filter
            if any(ext in image_url.lower() for ext in [".svg", ".gif", ".ico"]):
                return ""

            response = requests.get(image_url, stream=True, timeout=5)
            if response.status_code == 200:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tf:
                    for chunk in response.iter_content(1024):
                        tf.write(chunk)
                    temp_path = tf.name
                
                try:
                    caption = self.captioner.generate_caption(temp_path)
                finally:
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                return caption
        except Exception as e:
            # Silence expected SVG/Format errors if filter misses them
            if "identify image file" not in str(e):
                print(f"Error processing image {image_url}: {e}")
        return ""

    def process_table(self, table_html: str) -> str:
        """
        Attempts to parse HTML tables into JSON arrays.
        """
        try:
            dfs = pd.read_html(StringIO(table_html))
            if dfs:
                df = dfs[0]
                return df.to_json(orient="records")
        except Exception as e:
            print(f"Error processing table: {e}")
        return ""

    def process_document(self, file_path: str) -> str:
        """Extract text from a PDF or TXT file."""
        text = ""
        try:
            if file_path.lower().endswith('.pdf'):
                reader = PdfReader(file_path)
                for page in reader.pages:
                    extracted = page.extract_text()
                    if extracted:
                        text += extracted + "\n"
            else:
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    text = f.read()
            return text
        except Exception as e:
            print(f"Error processing doc: {e}")
            return ""
