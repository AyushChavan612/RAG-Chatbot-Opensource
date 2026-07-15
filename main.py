import asyncio
import concurrent.futures
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

# Import the hybrid retrieval function we just created
from api.rag import ask_question_sync 

# Setup Rate Limiting to protect your Gemini API key
limiter = Limiter(key_func=get_remote_address)
app = FastAPI(title="VirtueByte Internal API")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

class AskRequest(BaseModel):
    question: str

@app.get("/health")
def health_check():
    return {"status": "healthy"}

# response_class=PlainTextResponse forces the API to return a raw string for Streamlit
@app.post("/ask", response_class=PlainTextResponse)
@limiter.limit("20/minute")
async def ask_question(request: Request, body: AskRequest):
    loop = asyncio.get_event_loop()
    print(f"Processing question: {body.question}")
    
    try:
        # Run the RAG query safely in the background thread pool
        # This prevents the FastAPI server from freezing while Gemini generates text
        with concurrent.futures.ThreadPoolExecutor() as pool:
            result = await loop.run_in_executor(pool, ask_question_sync, body.question)
        
        # Return ONLY the answer string to the Streamlit frontend
        return result["answer"]
        
    except Exception as e:
        print(f"Error during retrieval/generation: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal Server Error during RAG pipeline.")