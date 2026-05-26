from fastapi import FastAPI, UploadFile, File
from pdf_parser import extract_text
from rag_pipeline import store_text, search_text
from llm import ask_llm
import shutil
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {"message": "PlantGPT Backend Running"}


@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):

    file_path = f"../docs/{file.filename}"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    pdf_text = extract_text(file_path)

    store_text(pdf_text)

    return {
        "message": f"{file.filename} uploaded successfully"
    }


@app.get("/ask")
def ask_question(question: str):

    results = search_text(question)

    context = "\n".join(results["documents"][0])

    answer = ask_llm(context, question)

    return {
        "answer": answer
    }