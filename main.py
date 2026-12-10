from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from rag import DocumentRAG
from schemas import QuestionInput


@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.rag = DocumentRAG()

    yield


app = FastAPI(
    title="Document Q&A Chatbot",
    description="RAG-based chatbot for college documents",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
def home():

    return {
        "message": "Document Q&A Chatbot is running"
    }


@app.get("/health")
def health(request: Request):

    return {
        "status": "healthy",
        "documents_loaded": len(
            request.app.state.rag.chunks
        )
    }


@app.post("/ask")
def ask_question(
    data: QuestionInput,
    request: Request
):

    try:

        result = request.app.state.rag.answer_question(
            data.question
        )

        return result

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )