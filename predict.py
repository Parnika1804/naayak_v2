import joblib
import os

# ── Department email lookup ───────────────────────────────────────────────────
DEPARTMENT_EMAILS = {
    "Delhi Jal Board":                 "cgro@delhijalboard.nic.in",
    "BSES Rajdhani":                   "customercare@bsesdelhi.com",
    "PWD Delhi":                       "pwd-delhi@nic.in",
    "MCD":                             "mcdonline@nic.in",
    "Delhi Health Services":           "dghs@delhi.gov.in",
    "Directorate of Education Delhi":  "doe@delhi.gov.in",
    "Delhi Police":                    "cp@delhipolice.gov.in",
    "Delhi Food and Civil Supplies":   "dfsc@nic.in",
    "Delhi Revenue Department":        "revenue@delhi.gov.in",
    "Delhi Social Welfare Department": "dsw@delhi.gov.in",
}

# ── Load saved models and vectorizer ─────────────────────────────────────────
BASE_DIR          = os.path.dirname(os.path.abspath(__file__))
department_model  = joblib.load(os.path.join(BASE_DIR, "department_model.pkl"))
urgency_model     = joblib.load(os.path.join(BASE_DIR, "urgency_model.pkl"))
vectorizer        = joblib.load(os.path.join(BASE_DIR, "vectorizer.pkl"))


def predict_department(complaint_text: str) -> dict:
    """Takes complaint text, returns predicted department, email and urgency."""

    features = vectorizer.transform([complaint_text])

    # predict department
    department    = department_model.predict(features)[0]
    dept_probs    = department_model.predict_proba(features)[0]
    dept_conf     = round(max(dept_probs) * 100, 2)

    # predict urgency
    urgency       = urgency_model.predict(features)[0]
    urg_probs     = urgency_model.predict_proba(features)[0]
    urg_conf      = round(max(urg_probs) * 100, 2)

    email         = DEPARTMENT_EMAILS.get(department, "cm@delhi.gov.in")

    return {
        "department":          department,
        "email":               email,
        "confidence":          dept_conf,
        "urgency":             urgency,
        "urgency_confidence":  urg_conf
    }


# ── Test ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    tests = [
        "Dwarka sector 6 mein 3 din se paani nahi aa raha hai",
        "Large potholes on Ring Road near Lajpat Nagar causing accidents",
        "Ration shop owner not giving full quantity in Rohini",
        "Transformer blast hua hai Rohini sector 11 mein",
        "Blood bank empty at government hospital in Vasant Kunj",
    ]

    print("Testing predict.py with urgency...\n")
    for t in tests:
        r = predict_department(t)
        print(f"Complaint  : {t}")
        print(f"Department : {r['department']} ({r['confidence']}%)")
        print(f"Urgency    : {r['urgency']} ({r['urgency_confidence']}%)")
        print(f"Email      : {r['email']}")
        print("-" * 60)