import re
from typing import Generator
from io import BytesIO
from gtts import gTTS
import base64
from app.models.ollama import get_llm
from app.rag.prompt import qa_prompt
from app.ingestion.embedder import PipelineEmbedder

# Initialize
llm = get_llm("mistral")
embedder = PipelineEmbedder()
vector_store = embedder.vector_store
retriever = vector_store.as_retriever(search_kwargs={"k": 4})

qa_chain = qa_prompt | llm

def generate_sentence_audio_b64(text: str) -> str:
    """Takes a sentence string, generates gTTS audio in-memory, returns base64."""
    try:
        tts = gTTS(text=text.strip(), lang='en', slow=False)
        fp = BytesIO()
        tts.write_to_fp(fp)
        fp.seek(0)
        return base64.b64encode(fp.read()).decode('utf-8')
    except Exception as e:
        print(f"gTTS Streaming Error: {e}")
        return ""

def stream_rag_response(query: str) -> Generator[dict, None, None]:
    """Retrieves context and streams response sentence by sentence."""
    q_clean = query.lower().replace("?", "").strip()
    greetings = ["hi", "hello", "hey", "how are you", "is it working", "are you working"]
    
    # Bypass logic
    if any(g == q_clean for g in greetings) or q_clean in greetings:
        ans = "Hello! I am your Antino AI Assistant. I am working perfectly and ready to help you!"
        b64_audio = generate_sentence_audio_b64(ans)
        yield {"text": ans, "audio": b64_audio}
        return

    # Compile and Execute LangGraph State Machine
    from app.rag.engine import process_state_graph
    try:
        context = process_state_graph(query)
    except Exception as e:
        print(f"LangGraph Orchestrator Error: {e}")
        context = ""

    # Streaming Generation
    buffer = ""
    # Punctuation that marks the end of a sentence
    sentence_delimiters = re.compile(r'(?<=[.!?\n])\s+')
    
    try:
        # Stream from LangChain
        for chunk in qa_chain.stream({"retrieved_context": context, "query": query}):
            buffer += chunk
            
            # Check if buffer contains a full sentence ending
            if any(mark in buffer for mark in ['. ', '? ', '! ', '.\n', '?\n', '!\n']):
                # Find the split point
                split_idx = -1
                for mark in ['. ', '? ', '! ', '.\n', '?\n', '!\n']:
                    idx = buffer.find(mark)
                    if idx != -1:
                        split_idx = idx + 2 # keep the punctuation
                        break
                        
                if split_idx != -1:
                    sentence = buffer[:split_idx].strip()
                    tail = buffer[split_idx:]
                    
                    if len(sentence) > 2:
                        b64_audio = generate_sentence_audio_b64(sentence)
                        yield {"text": sentence, "audio": b64_audio}
                    
                    buffer = tail # Keep remainder
        
        # Yield any remaining text
        if len(buffer.strip()) > 0:
            sentence = buffer.strip()
            b64_audio = generate_sentence_audio_b64(sentence)
            yield {"text": sentence, "audio": b64_audio}
            
    except Exception as e:
        print(f"RAG Stream Error: {e}")
        err_msg = "I encountered an error generating the response."
        yield {"text": err_msg, "audio": generate_sentence_audio_b64(err_msg)}
