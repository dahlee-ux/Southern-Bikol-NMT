import os
import csv
import torch
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel

BASE_MODEL = "facebook/nllb-200-distilled-600M"
ADAPTER_PATH = "models/southern-bikol-lora-adapter"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading tokenizer and trained model...")

tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH)
base_model = AutoModelForSeq2SeqLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32
)

model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.to(DEVICE)
model.eval()

print("Model loaded successfully!")

app = FastAPI(title="Southern Bikol-English Translator")

class TranslationRequest(BaseModel):
    text: str
    source_language: str = "Southern Bikol"
    target_language: str = "English"

class FeedbackRequest(BaseModel):
    source_text: str
    translated_text: str
    comment: str = ""

@app.get("/")
def home():
    return FileResponse("app/static/index.html")

@app.post("/api/v1/translate")
def translate(request: TranslationRequest):
    if not request.text.strip():
        return {"error": "Please enter a sentence."}

    if request.source_language != "Southern Bikol" or request.target_language != "English":
        return {"error": "Only Southern Bikol to English translation is supported."}

    inputs = tokenizer(
        request.text,
        return_tensors="pt",
        truncation=True,
        max_length=128
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            forced_bos_token_id=tokenizer.convert_tokens_to_ids("eng_Latn"),
            max_length=128
        )

    translated_text = tokenizer.batch_decode(
        outputs,
        skip_special_tokens=True
    )[0]

    return {
        "source_text": request.text,
        "translated_text": translated_text,
        "source_language": request.source_language,
        "target_language": request.target_language
    }

@app.post("/api/v1/feedback")
def submit_feedback(request: FeedbackRequest):
    feedback_file = "results/translation_feedback.csv"
    os.makedirs("results", exist_ok=True)

    file_exists = os.path.isfile(feedback_file)

    with open(feedback_file, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow([
                "Date",
                "Southern_Bikol",
                "English_Translation",
                "User_Comment"
            ])

        writer.writerow([
            datetime.now().isoformat(),
            request.source_text,
            request.translated_text,
            request.comment
        ])

    return {"message": "Feedback submitted successfully."}

if os.path.isdir("app/static"):
    app.mount("/static", StaticFiles(directory="app/static"), name="static")
