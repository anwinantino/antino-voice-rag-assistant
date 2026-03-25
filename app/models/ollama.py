import os
from langchain_community.llms import Ollama

def get_llm(model_name: str = "mistral"):
    """
    Returns an instance of Ollama LLM pointing to the local Ollama server.
    Defaults to mistral.
    """
    base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    return Ollama(model=model_name, base_url=base_url)
