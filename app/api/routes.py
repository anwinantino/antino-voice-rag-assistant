from fastapi import APIRouter, File, UploadFile, Request, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
import shutil
import os
import uuid
from app.utils.helpers import GraphState, ingestion_tracker

router = APIRouter()
# Trigger reload

scraper = WebScraper()
processor = DataProcessor()
embedder = PipelineEmbedder()
from langchain_core.documents import Document

from app.utils.helpers import GraphState, ingestion_tracker

router = APIRouter()
# Trigger reload

scraper = WebScraper()
processor = DataProcessor()
embedder = PipelineEmbedder()

class QueryRequest(BaseModel):
    query: str

class UploadRequest(BaseModel):
    url: str

@router.post("/voice-chat")
async def voice_chat(request: Request, audio: UploadFile = File(...)):
    """
    Receives an audio stream, runs the 5-agent LangGraph pipeline,
    and returns a TTS audio stream.
    """
    os.makedirs("app/assets", exist_ok=True)
    in_path = os.path.join("app/assets", f"in_{uuid.uuid4().hex}.wav")
    
    with open(in_path, "wb") as buffer:
        shutil.copyfileobj(audio.file, buffer)
        
    from app.models.whisper import STTModel
    from app.models.tts import TextToSpeech
    from app.rag.engine import get_rag_response
    
    # 1. Provide input audio to Whisper
    whisper = STTModel()
    text_query = whisper.speech_to_text(in_path)
    if not text_query:
        return JSONResponse(status_code=500, content={"error": "Failed to understand audio."})
        
    # 2. RAG QA
    answer = get_rag_response(text_query)
    
    # 3. TTS
    out_path = os.path.join("app/assets", f"out_{uuid.uuid4().hex}.wav")
    tts = TextToSpeech()
    out_path = tts.generate(answer, out_path)

    if out_path and os.path.exists(out_path):
        return FileResponse(out_path, media_type="audio/wav")
    else:
        return JSONResponse(status_code=500, content={"error": "Failed to generate output audio."})

@router.post("/voice-chat-stream")
async def voice_chat_stream(request: Request, audio: UploadFile = File(...)):
    """
    Receives an audio stream, transcribes it, and opens a Server-Sent Events (SSE)
    StreamingResponse to yield base64 audio and text sentence-by-sentence in real-time.
    """
    from fastapi.responses import StreamingResponse
    import json
    from app.models.whisper import STTModel
    from app.rag.stream import stream_rag_response

    os.makedirs("app/assets", exist_ok=True)
    in_path = os.path.join("app/assets", f"in_stream_{uuid.uuid4().hex}.wav")
    
    with open(in_path, "wb") as buffer:
        shutil.copyfileobj(audio.file, buffer)

    # Note: Using a generator function to yield SSE format
    async def sse_generator():
        try:
            # 1. Provide input audio to Whisper
            from app.models.whisper import STTModel
            stt = STTModel()
            text_query = stt.speech_to_text(in_path)
            
            if not text_query.strip():
                yield f"data: {json.dumps({'error': 'Failed to hear you. Please try again.'})}\n\n"
                return
                
            # Yield the recognized text back instantly so UI knows it heard correctly
            yield f"data: {json.dumps({'transcription': text_query})}\n\n"

            # 2. Stream Response chunks
            for chunk_data in stream_rag_response(text_query):
                yield f"data: {json.dumps(chunk_data)}\n\n"
                
            # Notify frontend stream is complete
            yield f"data: {json.dumps({'done': True})}\n\n"
            
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(sse_generator(), media_type="text/event-stream")

@router.post("/text-chat-stream")
async def text_chat_stream(request: Request, body: QueryRequest):
    """
    Receives Text JSON, processes it via the LangGraph Orchestrator, and streams
    SSE chunked audio back to the UI identically to the voice endpoint.
    """
    from fastapi.responses import StreamingResponse
    import json
    from app.rag.stream import stream_rag_response

    async def sse_generator():
        try:
            query = body.query
            if not query.strip():
                yield f"data: {json.dumps({'error': 'Empty query.'})}\n\n"
                return
                
            for chunk_data in stream_rag_response(query):
                yield f"data: {json.dumps(chunk_data)}\n\n"
                
            yield f"data: {json.dumps({'done': True})}\n\n"
            
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(sse_generator(), media_type="text/event-stream")

@router.post("/query")
async def text_query(request: Request, body: QueryRequest):
    """
    Text-in endpoint using LangGraph. Bypass audio processing conceptually by
    feeding initial state with query parameter populated.
    """
    from app.rag.engine import get_rag_response
    answer = get_rag_response(body.query)
    
    return {
        "query": body.query,
        "query_type": "text",
        "response": answer,
        "error": None
    }

def run_ingestion(url: str, task_id: str):
    print(f"Ingesting URL: {url}")
    try:
        ingestion_tracker.set_progress(task_id, 10)
        data = scraper.scrape(url)
        ingestion_tracker.set_progress(task_id, 40)
        documents = []
        
        # Process Text
        text_chunks = processor.process_text(data["text"])
        for chunk in text_chunks:
            documents.append(Document(page_content=chunk, metadata={"type": "text", "source": url}))
        ingestion_tracker.set_progress(task_id, 60)
            
        # Process Images
        img_urls = data.get("images", [])[:15] # Limit to 15 images to avoid "forever" ingestion
        total_imgs = len(img_urls)
        for i, img_url in enumerate(img_urls):
            # Calculate granular progress between 60% and 80%
            if total_imgs > 0:
                img_progress = 60 + int((i / total_imgs) * 20)
                ingestion_tracker.set_progress(task_id, img_progress)
                
            caption = processor.process_image(img_url)
            if caption:
                documents.append(Document(page_content=caption, metadata={"type": "image", "source": img_url}))
        
        ingestion_tracker.set_progress(task_id, 85)
                
        # Process Tables
        for table_html in data["tables"]:
            table_json = processor.process_table(table_html)
            if table_json:
                documents.append(Document(page_content=table_json, metadata={"type": "table", "source": url}))
        ingestion_tracker.set_progress(task_id, 90)
                
        # Embed and store
        embedder.ingest_documents(documents)
        ingestion_tracker.set_progress(task_id, 100)
        print("Ingestion complete.")
    except Exception as e:
        print(f"Ingestion failed: {e}")
        ingestion_tracker.set_progress(task_id, -1) # -1 for error

@router.post("/upload")
async def upload_document(body: UploadRequest, background_tasks: BackgroundTasks):
    """
    Trigger the ingestion pipeline for a given URL (or mock for PDFs/files).
    """
    if not body.url.startswith("http"):
        return JSONResponse(status_code=400, content={"error": "Please provide a valid URL."})
        
    task_id = str(uuid.uuid4())
    background_tasks.add_task(run_ingestion, body.url, task_id)
    return {"message": "Ingestion started in the background.", "task_id": task_id}

def run_document_ingestion(file_path: str, source_name: str, task_id: str):
    print(f"Ingesting Document: {source_name}")
    try:
        ingestion_tracker.set_progress(task_id, 20)
        text = processor.process_document(file_path)
        ingestion_tracker.set_progress(task_id, 60)
        documents = []
        text_chunks = processor.process_text(text)
        for chunk in text_chunks:
            documents.append(Document(page_content=chunk, metadata={"type": "text", "source": source_name}))
        ingestion_tracker.set_progress(task_id, 80)
        embedder.ingest_documents(documents)
        ingestion_tracker.set_progress(task_id, 100)
        print("Document Ingestion complete.")
    except Exception as e:
        print(f"Document Ingestion failed: {e}")
        ingestion_tracker.set_progress(task_id, -1)
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)

@router.post("/upload/document")
async def upload_file_document(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """Upload PDF or TXT to retrain knowledge base."""
    os.makedirs("app/assets", exist_ok=True)
    file_path = os.path.join("app/assets", f"{uuid.uuid4().hex}_{file.filename}")
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    task_id = str(uuid.uuid4())
    background_tasks.add_task(run_document_ingestion, file_path, file.filename, task_id)
    return {"message": f"Document '{file.filename}' ingestion started in the background.", "task_id": task_id}

@router.get("/ingestion-status/{task_id}")
async def get_ingestion_status(task_id: str):
    progress = ingestion_tracker.get_progress(task_id)
    return {"task_id": task_id, "progress": progress}

@router.get("/health")
async def health_check():
    return {"status": "healthy", "service": "Antino Voice-First Multimodal RAG Chatbot"}
