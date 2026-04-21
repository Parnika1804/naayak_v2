from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import random
import string
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

from predict import predict_department
from email_sender import process_complaint

app = FastAPI(title="Naayak V2 API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class ComplaintRequest(BaseModel):
    complaint_text: str
    citizen_name:   str = "Citizen"

def generate_ticket_id():
    digits = ''.join(random.choices(string.digits, k=5))
    return f"NAY-DL-2026-{digits}"


@app.get("/")
def root():
    return {"message": "Naayak V2 API is running", "version": "2.0", "city": "Delhi"}


@app.post("/submit")
def submit_complaint(request: ComplaintRequest):
    if not request.complaint_text.strip():
        raise HTTPException(status_code=400, detail="Complaint text cannot be empty")

    # step 1 — generate ticket ID and timestamp first
    ticket_id = generate_ticket_id()
    filed_at  = datetime.now().strftime("%d %B %Y at %I:%M %p")

    # step 2 — ML model predicts department and urgency
    prediction = predict_department(request.complaint_text)

    # step 3 — Gemini drafts email and Gmail sends it
    email_result = process_complaint(
        complaint_text   = request.complaint_text,
        department       = prediction["department"],
        department_email = prediction["email"],
        citizen_name     = request.citizen_name,
        urgency          = prediction["urgency"],
        ticket_id        = ticket_id,
        filed_at         = filed_at
    )

    return {
        "ticket_id":        ticket_id,
        "department":       prediction["department"],
        "department_email": prediction["email"],
        "urgency":          prediction["urgency"],
        "email_sent":       email_result["success"],
        "email_draft":      email_result["email_draft"],
        "filed_at":         filed_at
    }
