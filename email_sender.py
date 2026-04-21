import smtplib
import requests
import os
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_URL     = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent?key={GEMINI_API_KEY}"
GMAIL_USER     = os.getenv("GMAIL_USER")
GMAIL_PASSWORD = os.getenv("GMAIL_PASSWORD")
BCC_EMAIL      = os.getenv("GMAIL_USER")


def draft_email_via_gemini(complaint_text: str, department: str, citizen_name: str, urgency: str) -> str:
    """Ask Gemini to draft a formal legal grievance email body only (no Subject line)."""

    prompt = f"""Draft a formal legal grievance email body in English to the {department} of Delhi Government.

Complaint details:
- Citizen Name: {citizen_name}
- Complaint: {complaint_text}
- Urgency: {urgency}
- Date: {datetime.now().strftime("%d %B %Y")}

Requirements:
- Do NOT include a Subject line
- Address it to The Concerned Officer, {department}, Government of NCT of Delhi
- Use formal legal language with proper salutation
- Reference Article 21 of the Constitution of India where relevant
- Mention the urgency level ({urgency}) and its implications
- End with a request for action within 30 days
- Sign off as {citizen_name}
- Return only the email body, no markdown, no extra explanation"""

    body     = {"contents": [{"parts": [{"text": prompt}]}]}
    response = requests.post(GEMINI_URL, json=body)
    result   = response.json()

    if "candidates" not in result:
        print("Gemini error:", result)
        # fallback draft if API fails
        return f"""To,
The Concerned Officer,
{department},
Government of NCT of Delhi.

Respected Sir/Madam,

I, {citizen_name}, am writing to formally register a grievance regarding the following issue:

{complaint_text}

This matter is of {urgency} urgency and requires immediate attention. Kindly resolve this issue and respond within 30 days.

Yours faithfully,
{citizen_name}
Date: {datetime.now().strftime("%d %B %Y")}"""

    parts = result["candidates"][0]["content"]["parts"]
    text  = next(p["text"] for p in parts if "text" in p)
    return text.strip()


def send_email(
    to_email: str,
    email_body: str,
    citizen_name: str,
    department: str,
    urgency: str,
    ticket_id: str,
    filed_at: str
) -> bool:
    """Send HTML formatted email via Gmail SMTP."""

    urgency_prefix = "[URGENT] " if urgency == "High" else ""
    subject = f"{urgency_prefix}Citizen Grievance - {department} - {ticket_id}"

    # urgency banner colors
    if urgency == "High":
        banner_bg    = "#fdecea"
        banner_border = "#E8593C"
    elif urgency == "Medium":
        banner_bg    = "#fff8e1"
        banner_border = "#EF9F27"
    else:
        banner_bg    = "#e8f5e9"
        banner_border = "#1D9E75"

    html_text = f"""
<html>
<body style="font-family: Arial, sans-serif; max-width: 600px; margin: auto; padding: 20px;">

  <div style="background: #1D9E75; padding: 16px 20px; border-radius: 8px 8px 0 0;">
    <h2 style="color: white; margin: 0;">Naayak Grievance Portal</h2>
    <p style="color: #d0f0e8; margin: 4px 0 0;">AI-Powered Citizen Grievance Redressal — Delhi</p>
  </div>

  <div style="border: 1px solid #e0e0e0; border-top: none; padding: 20px; border-radius: 0 0 8px 8px;">

    <div style="background: {banner_bg};
                border-left: 4px solid {banner_border};
                padding: 10px 14px; border-radius: 4px; margin-bottom: 20px;">
      <strong>Urgency Level: {urgency}</strong> — Complaint filed by {citizen_name} via Naayak V2
    </div>

    <div style="white-space: pre-line; line-height: 1.7; color: #333;">
{email_body}
    </div>

    <hr style="border: none; border-top: 1px solid #e0e0e0; margin: 24px 0;">

    <table style="width: 100%; font-size: 13px; color: #555;">
      <tr>
        <td style="padding: 4px 0;"><strong>Complaint ID</strong></td>
        <td style="padding: 4px 0;">{ticket_id}</td>
      </tr>
      <tr>
        <td style="padding: 4px 0;"><strong>Filed on</strong></td>
        <td style="padding: 4px 0;">{filed_at}</td>
      </tr>
      <tr>
        <td style="padding: 4px 0;"><strong>Citizen Name</strong></td>
        <td style="padding: 4px 0;">{citizen_name}</td>
      </tr>
      <tr>
        <td style="padding: 4px 0;"><strong>Urgency</strong></td>
        <td style="padding: 4px 0;">{urgency}</td>
      </tr>
      <tr>
        <td style="padding: 4px 0;"><strong>Department</strong></td>
        <td style="padding: 4px 0;">{department}</td>
      </tr>
    </table>

    <hr style="border: none; border-top: 1px solid #e0e0e0; margin: 24px 0;">

    <p style="font-size: 12px; color: #999; text-align: center;">
      This complaint was filed via Naayak — AI Grievance Redressal System for Delhi Citizens.<br>
      For queries: <a href="mailto:{GMAIL_USER}" style="color: #1D9E75;">{GMAIL_USER}</a>
    </p>

  </div>
</body>
</html>
"""

    plain_text = f"""
{email_body}

---
Complaint ID  : {ticket_id}
Filed on      : {filed_at}
Citizen Name  : {citizen_name}
Urgency       : {urgency}
Department    : {department}

This complaint was filed via Naayak — AI Grievance Redressal System for Delhi Citizens.
For queries: {GMAIL_USER}
"""

    msg            = MIMEMultipart("alternative")
    msg["From"]    = f"Naayak Grievance Portal <{GMAIL_USER}>"
    msg["To"]      = to_email
    msg["Subject"] = subject
    msg["Bcc"]     = BCC_EMAIL

    msg.attach(MIMEText(plain_text, "plain"))
    msg.attach(MIMEText(html_text, "html"))

    try:
        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(GMAIL_USER, GMAIL_PASSWORD)
        all_recipients = [to_email, BCC_EMAIL]
        server.sendmail(GMAIL_USER, all_recipients, msg.as_string())
        server.quit()
        print(f"Email sent successfully to {to_email}")
        return True
    except smtplib.SMTPAuthenticationError:
        print("Gmail authentication failed. Check your App Password in .env")
        return False
    except smtplib.SMTPException as e:
        print(f"SMTP error: {e}")
        return False
    except Exception as e:
        print(f"Failed to send email: {e}")
        return False


def process_complaint(
    complaint_text: str,
    department: str,
    department_email: str,
    citizen_name: str,
    urgency: str = "Medium",
    ticket_id: str = "NAY-DL-2026-00000",
    filed_at: str = None
) -> dict:
    """Full pipeline — draft email via Gemini and send as HTML via Gmail."""

    if filed_at is None:
        filed_at = datetime.now().strftime("%d %B %Y at %I:%M %p")

    print(f"Drafting email for: {department} | Urgency: {urgency}")
    email_body = draft_email_via_gemini(complaint_text, department, citizen_name, urgency)

    print(f"Sending email to: {department_email}")
    success = send_email(
        to_email     = department_email,
        email_body   = email_body,
        citizen_name = citizen_name,
        department   = department,
        urgency      = urgency,
        ticket_id    = ticket_id,
        filed_at     = filed_at
    )

    return {
        "success":          success,
        "department":       department,
        "department_email": department_email,
        "email_draft":      email_body
    }


# ── Test ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    result = process_complaint(
        complaint_text   = "Dwarka sector 6 mein 3 din se paani nahi aa raha hai",
        department       = "Delhi Jal Board",
        department_email = GMAIL_USER,
        citizen_name     = "Ramesh Kumar",
        urgency          = "High",
        ticket_id        = "NAY-DL-2026-00001"
    )
    print("\n--- Email Draft ---")
    print(result["email_draft"])
    print("\n--- Status ---")
    print("Sent!" if result["success"] else "Failed.")
