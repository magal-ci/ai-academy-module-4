import os
import subprocess
from PyPDF2 import PdfReader
from fastapi import FastAPI, File, HTTPException, UploadFile, Form
from typing import List
import chromadb
import spacy
import uuid
from sentence_transformers import SentenceTransformer
import requests
import whisper


app = FastAPI()
chroma_client = chromadb.PersistentClient(path="chroma_db")
collection = chroma_client.get_or_create_collection(name="data", metadata={"hnsw:space": "cosine"})
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
nlp = spacy.load("en_core_web_sm")
LLM_HOST = os.getenv("LLM_HOST", "http://localhost:1234")
LLM_MODEL_ID = os.getenv("LLM_MODEL_ID", "google/gemma-3-4b")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")


def create_semantic_chunks(text: str, chunk_size: int = 3) -> List[str]:
    if not text or not text.strip():
        return []

    doc = nlp(text)
    sentences = list(doc.sents)
    chunks = []

    for i in range(0, len(sentences), chunk_size):
        chunk_sents = sentences[i:i + chunk_size]
        chunk_text = " ".join([sent.text for sent in chunk_sents])
        chunks.append(chunk_text)

    return chunks


def generate_answer(context: str, question: str) -> str:
    if not context or not context.strip():
        return f"Insufficient data in context to answer the question: {question}"

    payload = {
        "model": LLM_MODEL_ID,
        "messages": [{"role": "user", "content": f"""Context:
        {context}
        Question:
        {question} - Answer in exact same language as question
        Answer:"""}],
        "temperature": 0,
        "max_tokens": 512,
        "stream": False
    }

    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}" if LLM_API_KEY else "",
        "Content-Type": "application/json",
        "Accept": "application/json"
    }

    url = f"{LLM_HOST}/v1/chat/completions"

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=30)

        if response.status_code == 200:
            data = response.json()
            return data.get("choices", [{}])[0].get("message", {}).get("content", "")
        else:
            return f"LLM API Error (code {response.status_code}): {response.text[:500]}"
    except requests.exceptions.ConnectionError:
        return "No connection to LM Studio. Ensure the server is running on port 1234."
    except Exception as e:
        return f"Error message: {str(e)}"


def extract_audio_from_video(video_file):
    try:
        video_dir = os.path.dirname(os.path.abspath(__file__))
        audio_folder_path = os.path.join(video_dir, "audio")
        os.makedirs(audio_folder_path, exist_ok=True)

        filename_parts = video_file.filename.rsplit(".", 1)
        base_name = "".join(filename_parts[:-1]) + "_audio.m4a"
        temp_video_path = os.path.join(video_dir, base_name)
        audio_output_path = os.path.join(audio_folder_path, base_name)

        with open(temp_video_path, "wb") as f:
            for chunk in iter(lambda: video_file.file.read(4096), b""):
                f.write(chunk)

        command = ["ffmpeg", "-i", temp_video_path, "-vn", "-c:a", "copy", audio_output_path, "-y"]
        result = subprocess.run(command, check=True, capture_output=True, text=False)

        if not os.path.exists(audio_output_path):
            return None

        with open(audio_output_path, "rb") as f:
            audio_data = f.read()

        return audio_data
    
    except Exception as e:
        try:
            if 'temp_video_path' in locals():
                os.unlink(temp_video_path)
        except:
            pass
        return None

def transcribe_audio_to_text(audio_path):
    
    try:

        model = whisper.load_model("base")

        result = model.transcribe(audio_path, temperature=0)
        
        return result
    
    except Exception as e:
        print(f"Transcription error: {e}")
        return None

@app.post("/api/v1/question/pdf")
async def pdf(question: str, file: UploadFile = File(description="PDF file for RAG analysis")):
    if not file or file.filename == "":
        raise HTTPException(status_code=400, detail="no file provided")

    try:
        reader = PdfReader(file.file)
        text = ""

        for page in reader.pages:
            page_text = page.extract_text() or ""
            text += page_text

        if not text or not text.strip():
            raise HTTPException(status_code=400, detail="No content in PDF file.")

        chunks = create_semantic_chunks(text)
        id_list = []
        chunk_list = []

        for _, chunk in enumerate(chunks):
            unique_id = str(uuid.uuid4())
            id_list.append(unique_id)
            chunk_list.append(chunk)

        embeddings = embedding_model.encode(chunk_list).tolist()
        collection.add(
            ids=id_list,
            documents=chunk_list,
            embeddings=embeddings,
            metadatas=[{"source": file.filename}] * len(chunks)
        )

        question_embedding = embedding_model.encode([question]).tolist()[0]
        query_embeddings = [question_embedding]

        results = collection.query(
            query_embeddings=query_embeddings,
            n_results=3,
            include=["documents", "metadatas"]
        )

        if not results or not results.get("documents"):
            return {
                "answer": generate_answer(text[:2000], question),
                "chunks_stored": len(chunks),
                "status": "success"
            }

        retrieved_chunks = []

        for doc_list in results["documents"]:
            batch = doc_list[0] if isinstance(doc_list[0], list) else doc_list
            for item in (batch if isinstance(batch, list) else [batch]):
                if isinstance(item, str):
                    retrieved_chunks.append(item.strip())

        if not retrieved_chunks and text:
            retrieved_chunks = [text]

        context_text = "\n\n".join(retrieved_chunks[:3]) if retrieved_chunks else ""
        final_answer = generate_answer(context_text, question)
        return {
            "answer": final_answer,
            "chunks_stored": len(chunks),
            "status": "success"
        }

    except TypeError as e:
        raise HTTPException(status_code=500, detail=str(e))

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/question/video/")
async def video(question: str, video: UploadFile = File(description="Video file")):
    if not video or video.filename == "":
        raise HTTPException(status_code=400, detail="no video file provided")

    try:
        audio_data = extract_audio_from_video(video)

        if audio_data is None:
            raise HTTPException(status_code=500, detail="Failed to extract audio from video.")
    
        base_name = os.path.basename(video.filename).rsplit(".", 1)[0] + "_audio.m4a"
        temp_file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audio", base_name)

        result = transcribe_audio_to_text(temp_file_path)

        chunks = create_semantic_chunks(result['text'])
        id_list = []
        chunk_list = []

        for _, chunk in enumerate(chunks):
            unique_id = str(uuid.uuid4())
            id_list.append(unique_id)
            chunk_list.append(chunk)

        embeddings = embedding_model.encode(chunk_list).tolist()
        collection.add(
            ids=id_list,
            documents=chunk_list,
            embeddings=embeddings,
            metadatas=[{"source": video.filename}] * len(chunks)
        )

        question_embedding = embedding_model.encode([question]).tolist()[0]
        query_embeddings = [question_embedding]

        results = collection.query(
            query_embeddings=query_embeddings,
            n_results=3,
            include=["documents", "metadatas"]
        )

        if not results or not results.get("documents"):
            return {
                "answer": generate_answer(result['text'][:2000], question),
                "chunks_stored": len(chunks),
                "status": "success"
            }

        retrieved_chunks = []

        for doc_list in results["documents"]:
            batch = doc_list[0] if isinstance(doc_list[0], list) else doc_list
            for item in (batch if isinstance(batch, list) else [batch]):
                if isinstance(item, str):
                    retrieved_chunks.append(item.strip())

        if not retrieved_chunks and result['text']:
            retrieved_chunks = [result['text']]

        context_text = "\n\n".join(retrieved_chunks[:3]) if retrieved_chunks else ""
        final_answer = generate_answer(context_text, question)
        
        return {
            "answer": final_answer,
            "chunks_stored": len(chunks),
            "status": "success"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
