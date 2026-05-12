from fastapi import (
    FastAPI,
    UploadFile,
    File
)

from fastapi.middleware.cors import CORSMiddleware

from pydantic import BaseModel

import shutil

from ai_engine import (
    ask_ai,
    load_pdf
)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):

    message: str


@app.get("/")
def home():

    return {
        "message": "AI Chatbot Running"
    }


# CHAT
@app.post("/chat")
def chat(data: ChatRequest):

    answer = ask_ai(data.message)

    return {
        "answer": answer
    }


# PDF UPLOAD
@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    file_path = f"uploads/{file.filename}"

    with open(file_path, "wb") as buffer:

        shutil.copyfileobj(
            file.file,
            buffer
        )

    result = load_pdf(file_path)

    return {
        "message": result
    }