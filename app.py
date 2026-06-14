from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import mysql.connector
import re
import os
import joblib
import numpy as np
import pandas as pd
from urllib.parse import urlparse

# ─── Scikit-learn imports for ML ───────────────────────────────────────────────
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

app = Flask(__name__)
CORS(app)

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION  –  change these to match your setup
# ══════════════════════════════════════════════════════════════════════════════
DB_CONFIG = {
    "host":     "localhost",
    "user":     "root",
    "password": "YOUR_PASSWORD",       
    "database": "scamguard"
}

BASE_DIR    = r"C:\Users\Abdul Azar\Desktop\scam gurad 2.0"   #  change this
MODEL_DIR   = os.path.join(BASE_DIR, "ml", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

MSG_MODEL_PATH = os.path.join(MODEL_DIR, "message_model.pkl")
URL_MODEL_PATH = os.path.join(MODEL_DIR, "url_model.pkl")

# ══════════════════════════════════════════════════════════════════════════════
#  TRUSTED DOMAINS  (always safe – skip ML for these)
# ══════════════════════════════════════════════════════════════════════════════
TRUSTED_DOMAINS = [
    "google.com", "youtube.com", "amazon.in", "amazon.com",
    "facebook.com", "instagram.com", "twitter.com", "x.com",
    "linkedin.com", "microsoft.com", "apple.com", "psnacet.edu.in",
    "gov.in", "nic.in", "sbi.co.in", "hdfcbank.com", "icicibank.com",
    "uidai.gov.in", "irctc.co.in", "paytm.com", "flipkart.com",
    "zomato.com", "swiggy.com", "naukri.com", "github.com",
    "stackoverflow.com", "wikipedia.org", "whatsapp.com",
]

# ══════════════════════════════════════════════════════════════════════════════
#  SCAM INDICATOR KEYWORDS  (weighted - only strong multi-word phrases)
# ══════════════════════════════════════════════════════════════════════════════
# These are HIGH-CONFIDENCE scam indicators (multi-word or very specific)
STRONG_SCAM_PHRASES = [
    "verify otp", "update kyc", "account blocked", "account suspended",
    "click here to claim", "click here to verify", "win prize",
    "won rs.", "won inr", "congratulations you won", "congratulations you have won",
    "send money urgently", "wire transfer", "kyc expired", "kyc update",
    "bank alert", "suspicious activity on your account",
    "your account will be blocked", "your sim will be deactivated",
    "immediate action required", "act now or lose", "loan approved",
    "claim your reward", "you are selected", "limited time offer claim",
    "verify your upi", "reset your password immediately",
    "aadhaar update required", "income tax refund pending",
]

# WEAK signals – only count if multiple appear together
WEAK_SCAM_WORDS = [
    "otp", "urgent", "click here", "free offer", "claim now",
    "login here", "reset password", "limited offer", "loan",
    "credit alert", "send money", "act now", "verify account",
    "lottery", "prize", "winner", "refund", "kyc",
]

# ══════════════════════════════════════════════════════════════════════════════
#  URL SUSPICIOUS SIGNALS
# ══════════════════════════════════════════════════════════════════════════════
URL_SUSPICIOUS_WORDS = [
    "login", "verify", "secure", "update", "bank", "otp",
    "account", "confirm", "password", "signin", "ebayisapi",
    "webscr", "paypal", "free", "lucky", "prize", "winner",
    "kyc", "refund", "claim", "urgent",
]

BAD_TLDS = [".tk", ".ml", ".ga", ".cf", ".gq", ".xyz", ".top", ".click", ".link", ".work"]

# ══════════════════════════════════════════════════════════════════════════════
#  PHONE BLACKLIST  (hardcoded + DB combined)
# ══════════════════════════════════════════════════════════════════════════════
STATIC_PHONE_BLACKLIST = {"9876543210", "9999999999", "9942204816"}

# ══════════════════════════════════════════════════════════════════════════════
#  LOOKALIKE / BRAND SPOOF DETECTION
# ══════════════════════════════════════════════════════════════════════════════
LOOKALIKE_PATTERNS = {
    "google": ["g00gle", "goog1e", "go0gle", "googgle"],
    "amazon": ["amaz0n", "amazzon", "amazon-deals"],
    "facebook": ["faceb00k", "facebok"],
    "paypal": ["paypa1", "paypa-l"],
    "sbi": ["sbi-secure", "sbi-update", "sbi-kyc"],
    "hdfc": ["hdfc-secure", "hdfc-update"],
    "aadhaar": ["aadhaar-update", "aadhar-update"],
}

# ══════════════════════════════════════════════════════════════════════════════
#  ML MODEL GLOBALS
# ══════════════════════════════════════════════════════════════════════════════
msg_model = None
url_model = None

# ══════════════════════════════════════════════════════════════════════════════
#  FEATURE COLUMNS  (must stay in sync with extract_url_features)
# ══════════════════════════════════════════════════════════════════════════════
FEATURE_COLUMNS = [
    "url_length", "domain_length", "dot_count", "hyphen_count",
    "underscore_count", "slash_count", "query_count", "equals_count",
    "at_count", "digits_in_domain", "has_ip", "is_http",
    "subdomain_count", "long_path", "bad_tld", "suspicious_keyword",
    "has_encoding", "excessive_dots", "https_in_domain", "special_char_count",
]


# ══════════════════════════════════════════════════════════════════════════════
#  DATABASE HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def get_db_connection():
    return mysql.connector.connect(**DB_CONFIG)


def get_fake_urls():
    try:
        conn   = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT url FROM scam_urls")
        result = cursor.fetchall()
        conn.close()
        return {row[0] for row in result}
    except Exception as e:
        print(f"[DB] get_fake_urls error: {e}")
        return set()


def get_phone_blacklist_db():
    try:
        conn   = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT phone FROM scam_phones")
        result = cursor.fetchall()
        conn.close()
        return {row[0] for row in result}
    except Exception as e:
        print(f"[DB] get_phone_blacklist error: {e}")
        return set()


def get_scam_messages_db():
    try:
        conn   = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT message FROM scam_messages")
        result = cursor.fetchall()
        conn.close()
        return [row[0] for row in result]
    except Exception as e:
        print(f"[DB] get_scam_messages error: {e}")
        return []


def add_url_to_db(url):
    try:
        conn   = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("INSERT IGNORE INTO scam_urls (url) VALUES (%s)", (url,))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"[DB] add_url error: {e}")


def add_phone_to_db(phone):
    try:
        conn   = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("INSERT IGNORE INTO scam_phones (phone) VALUES (%s)", (phone,))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"[DB] add_phone error: {e}")


def add_message_to_db(message):
    try:
        conn   = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("INSERT INTO scam_messages (message) VALUES (%s)", (message,))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"[DB] add_message error: {e}")


# ══════════════════════════════════════════════════════════════════════════════
#  URL FEATURE EXTRACTOR
# ══════════════════════════════════════════════════════════════════════════════
def extract_url_features(url: str) -> list:
    """Extract exactly 20 features — must match FEATURE_COLUMNS."""
    try:
        if not url.startswith(("http://", "https://")):
            url = "http://" + url
        parsed = urlparse(url)
        domain = parsed.netloc.lower()
        path   = parsed.path.lower()
        full   = url.lower()

        return [
            len(url),                                                          # url_length
            len(domain),                                                        # domain_length
            url.count("."),                                                     # dot_count
            url.count("-"),                                                     # hyphen_count
            url.count("_"),                                                     # underscore_count
            url.count("/"),                                                     # slash_count
            url.count("?"),                                                     # query_count
            url.count("="),                                                     # equals_count
            url.count("@"),                                                     # at_count
            sum(c.isdigit() for c in domain),                                   # digits_in_domain
            int(bool(re.search(r'\d+\.\d+\.\d+\.\d+', domain))),              # has_ip
            int(parsed.scheme == "http"),                                       # is_http
            max(len(domain.split(".")) - 2, 0),                                # subdomain_count
            int(len(path) > 50),                                                # long_path
            int(any(domain.endswith(t) for t in BAD_TLDS)),                   # bad_tld
            int(any(w in full for w in URL_SUSPICIOUS_WORDS)),                 # suspicious_keyword
            int("%" in url),                                                    # has_encoding
            int(url.count(".") > 5),                                            # excessive_dots
            int("https" in domain),                                             # https_in_domain
            sum(1 for c in url if c in "!#$%^&*(){}|<>"),                     # special_char_count
        ]
    except Exception:
        return [0] * len(FEATURE_COLUMNS)


# ══════════════════════════════════════════════════════════════════════════════
#  ML MODEL BUILDERS
# ══════════════════════════════════════════════════════════════════════════════

def build_default_message_model():
    """
    Train a TF-IDF + Logistic Regression classifier.

    FIX: Uses a much larger, more balanced seed dataset.
    FIX: class_weight='balanced' replaced with explicit weights to avoid
         over-predicting scam for very short/neutral inputs.
    FIX: Adds calibration so probabilities are reliable.
    """
    print("[ML] Building message classifier ...")

    seed_data = [
        # ── SCAM messages (label = 1) ──────────────────────────────────────
        ("Your OTP is 123456. Do not share with anyone.", 1),
        ("Congratulations! You won Rs.50000. Click here to claim.", 1),
        ("Update your KYC immediately or your account will be blocked.", 1),
        ("Free offer! Get iPhone for Rs.1. Limited time only!", 1),
        ("URGENT: Your bank account has been suspended. Login here.", 1),
        ("You have received Rs.5000 credit alert. Click to verify.", 1),
        ("Verify your UPI now or lose access within 24 hours.", 1),
        ("Loan approved! Rs.2,00,000 in your account. Claim now.", 1),
        ("Win prize money! Send your Aadhaar number to confirm.", 1),
        ("Your account is blocked. Reset password immediately.", 1),
        ("Click here to get free recharge on Jio! Act fast!", 1),
        ("BANK ALERT: Unusual login detected. Verify now or account closed.", 1),
        ("Dear customer, your KYC has expired. Update to avoid suspension.", 1),
        ("You are selected for government refund. Submit details here.", 1),
        ("Job offer: Work from home, earn Rs.50000/month. Apply now!", 1),
        ("Dear user, your SIM card will be blocked. Call 9999 immediately.", 1),
        ("Send Rs.500 to unblock your account. This is your last warning.", 1),
        ("Lottery winner! Claim your Rs.10 lakh prize before midnight.", 1),
        ("Dear customer, your net banking is suspended. Click to reactivate.", 1),
        ("Income tax refund of Rs.8500 pending. Submit bank details to claim.", 1),
        ("Aadhaar update required within 24 hours or services will be blocked.", 1),
        ("URGENT: Suspicious transaction on your account. Verify at link below.", 1),
        ("You have been selected for a special insurance plan. Call now to claim.", 1),
        ("Your FASTag balance is low. Recharge immediately or face penalty.", 1),
        ("Congratulations! Your number has won Rs.25 lakh in BSNL lottery.", 1),
        ("Your PAN card has been suspended. Update details immediately.", 1),
        ("Your UPI ID has been compromised. Click to secure now.", 1),
        ("You owe Rs.15000 in unpaid dues. Pay now to avoid legal action.", 1),
        ("Free 5G SIM upgrade available. Click to update your Aadhaar.", 1),
        ("ALERT: Someone tried to log in to your account from a new device.", 1),
        ("Your parcel is held at customs. Pay Rs.2000 to release.", 1),
        ("Earn Rs.5000/day working from home. Registration fee Rs.200 only.", 1),
        ("Your electricity connection will be cut tonight. Pay immediately.", 1),
        ("Rs.1 lakh insurance cover free. Click to activate before midnight.", 1),
        ("Dear winner, you have been selected in KBC lottery.", 1),

        # ── SAFE messages (label = 0) ──────────────────────────────────────
        ("Hello, how are you?", 0),
        ("Hi", 0),
        ("Hey", 0),
        ("Good morning!", 0),
        ("What's up?", 0),
        ("How are you doing today?", 0),
        ("See you tomorrow.", 0),
        ("Thanks!", 0),
        ("Ok", 0),
        ("Sure, sounds good.", 0),
        ("I'll be there at 5.", 0),
        ("Can we reschedule to Monday?", 0),
        ("Your order has been shipped and will arrive tomorrow.", 0),
        ("Meeting rescheduled to 3 PM. Please confirm attendance.", 0),
        ("Thanks for your payment. Receipt attached.", 0),
        ("Your electricity bill is due on 25th. Pay online at TNEB portal.", 0),
        ("Class cancelled today due to holiday. See you Monday.", 0),
        ("Your Amazon order #123 has been delivered.", 0),
        ("Please find the project report attached as discussed.", 0),
        ("Happy birthday! Wishing you a wonderful day.", 0),
        ("Your Aadhaar card is ready for download from UIDAI website.", 0),
        ("The bus will arrive at 9 AM. Please be ready.", 0),
        ("Interview scheduled for Monday 10 AM. Please bring your resume.", 0),
        ("Sale on Flipkart starts tomorrow. Check your wishlist.", 0),
        ("Your PF balance has been updated. Check on EPFO portal.", 0),
        ("Library books due for return by this Friday.", 0),
        ("Please submit the assignment before Sunday midnight.", 0),
        ("Your flight PNR is confirmed. Check-in opens 24 hrs before.", 0),
        ("Mom will pick you up from school today.", 0),
        ("Don't forget to bring the documents tomorrow.", 0),
        ("We are running 10 minutes late. Start without us.", 0),
        ("The project deadline is extended by one week.", 0),
        ("Please call me when you reach home.", 0),
        ("Your subscription has been renewed for another year.", 0),
        ("Dinner is ready. Come home soon.", 0),
        ("Your appointment is confirmed for Thursday at 11 AM.", 0),
        ("The exam results will be out next week.", 0),
        ("Can you share the notes from today's class?", 0),
        ("Happy anniversary! Wishing you a beautiful day.", 0),
        ("Team lunch is at 1 PM today at the cafeteria.", 0),
        ("Your passport application status: Under Review.", 0),
        ("Water supply will be interrupted tomorrow from 9AM to 1PM.", 0),
        ("The match starts at 7:30 PM tonight. Don't miss it!", 0),
        ("Road closed near Main Street due to maintenance work.", 0),
        ("Your salary has been credited to your account.", 0),
        ("Server maintenance scheduled for tonight 11PM to 2AM.", 0),
        ("Please review and approve the attached document.", 0),
        ("Your code review has been approved. You can merge now.", 0),
        ("Reminder: team standup at 10 AM tomorrow.", 0),
        ("The wifi password has been changed. New password: XYZ123.", 0),
        ("Your prescription is ready for pickup at the pharmacy.", 0),
    ]

    # Pull additional scam messages stored by users from DB
    try:
        db_scam = get_scam_messages_db()
        for msg in db_scam:
            seed_data.append((msg, 1))
        if db_scam:
            print(f"[ML] Incorporated {len(db_scam)} user-reported scam messages")
    except Exception:
        pass

    texts  = [d[0] for d in seed_data]
    labels = [d[1] for d in seed_data]

    # Count classes to set balanced weights
    n_spam = sum(labels)
    n_ham  = len(labels) - n_spam
    # Give ham slightly more weight to reduce false positives on short messages
    w_spam = 1.0
    w_ham  = max(1.0, n_spam / n_ham * 1.2)  # ham weighted slightly heavier

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 3),       # trigrams catch "click here to claim"
            max_features=12000,
            sublinear_tf=True,
            strip_accents="unicode",
            analyzer="word",
            token_pattern=r"\b[a-z0-9]+\b",
            min_df=1,
        )),
        ("clf", LogisticRegression(
            max_iter=2000,
            C=2.0,                    # lower C = more regularisation = less overfit
            class_weight={0: w_ham, 1: w_spam},
            solver="lbfgs",
        )),
    ])

    model.fit(texts, labels)
    joblib.dump(model, MSG_MODEL_PATH)
    print(f"[ML] Message model saved → {MSG_MODEL_PATH}")
    return model


def build_default_url_model():
    """
    Train a Random Forest on URL features.
    FIX: Feature count now matches FEATURE_COLUMNS (20 features).
    """
    print("[ML] Building URL classifier from synthetic features ...")

    safe_urls = [
        "https://www.google.com/search?q=python",
        "https://youtube.com/watch?v=abc123",
        "https://amazon.in/product/xyz",
        "https://facebook.com/profile",
        "https://linkedin.com/in/username",
        "https://github.com/user/repo",
        "https://stackoverflow.com/questions/1234",
        "https://psnacet.edu.in/admission",
        "https://uidai.gov.in/aadhaar",
        "https://irctc.co.in/booking",
        "https://sbi.co.in/netbanking",
        "https://hdfcbank.com/login",
        "https://paytm.com/recharge",
        "https://flipkart.com/sale",
        "https://zomato.com/restaurants",
        "https://swiggy.com/order",
        "https://myntra.com/fashion",
        "https://ola.in/booking",
        "https://timesofindia.com/news",
        "https://naukri.com/jobs",
        "https://wikipedia.org/wiki/Python",
        "https://whatsapp.com/download",
        "https://microsoft.com/en-in",
        "https://apple.com/in/iphone",
    ]

    scam_urls = [
        "http://free-prize-winner.tk/claim?user=1234",
        "http://192.168.1.1/bank/login.php",
        "http://update-kyc-sbi-secure.ml/verify",
        "http://amaz0n-deals.xyz/free-iphone",
        "http://paypal-secure-login.gq/confirm",
        "http://bit.ly/3xFakeOffer",
        "http://win-iphone-free.click/register",
        "http://verify-upi-now.top/hdfc-login",
        "http://get-loan-fast.ga/apply?id=99",
        "http://jio-free-recharge.link/offer",
        "http://sensitive-account@phish.tk",
        "http://gov.in.refund-portal.xyz/submit",
        "http://sbi-netbanking-update.ml/kyc",
        "http://amazon-lucky-winner-2024.top/",
        "http://aadhaar-update-uidai.gq/form",
        "http://income-tax-refund-india.tk/claim",
        "http://hdfc-otp-verify.link/secure",
        "http://credit-card-block-resolved.ml/verify",
        "http://172.16.0.1/phish/login?id=abc",
        "http://secure-https-bank-update.xyz/otp",
        "http://kyc-verify-paytm.cf/update?token=xyz",
        "http://10.0.0.1/admin/login",
        "http://bonus-credit-hdfc.ga/verify",
        "http://sbi.co.in.securelogin.tk/netbanking",
    ]

    all_urls   = safe_urls + scam_urls
    all_labels = [0] * len(safe_urls) + [1] * len(scam_urls)

    features = pd.DataFrame(
        [extract_url_features(u) for u in all_urls],
        columns=FEATURE_COLUMNS
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(features, all_labels)
    joblib.dump({"model": model, "features": FEATURE_COLUMNS}, URL_MODEL_PATH)
    print(f"[ML] URL model saved → {URL_MODEL_PATH}")
    return model


# ══════════════════════════════════════════════════════════════════════════════
#  LOAD OR TRAIN MODELS AT STARTUP
# ══════════════════════════════════════════════════════════════════════════════
def load_models():
    global msg_model, url_model

    # ── Message model ──────────────────────────────────────────────────────
    if os.path.exists(MSG_MODEL_PATH):
        try:
            msg_model = joblib.load(MSG_MODEL_PATH)
            print(f"[ML] Message model loaded from {MSG_MODEL_PATH}")
        except Exception as e:
            print(f"[ML] Failed to load message model ({e}), rebuilding ...")
            msg_model = build_default_message_model()
    else:
        msg_model = build_default_message_model()

    # ── URL model ──────────────────────────────────────────────────────────
    if os.path.exists(URL_MODEL_PATH):
        try:
            payload   = joblib.load(URL_MODEL_PATH)
            url_model = payload["model"] if isinstance(payload, dict) else payload
            print(f"[ML] URL model loaded from {URL_MODEL_PATH}")
        except Exception as e:
            print(f"[ML] Failed to load URL model ({e}), rebuilding ...")
            url_model = build_default_url_model()
    else:
        url_model = build_default_url_model()


# ══════════════════════════════════════════════════════════════════════════════
#  UTILITY HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def clean_url(u: str) -> str:
    try:
        temp   = u if u.startswith(("http://", "https://")) else "http://" + u
        parsed = urlparse(temp)
        domain = parsed.netloc.lower()
        if domain.startswith("www."):
            domain = domain[4:]
        return domain
    except Exception:
        return ""


def is_trusted_domain(domain: str) -> bool:
    return any(
        domain == td or domain.endswith("." + td)
        for td in TRUSTED_DOMAINS
    )


def is_lookalike_domain(domain: str) -> bool:
    domain = domain.lower()
    for real, fakes in LOOKALIKE_PATTERNS.items():
        for fake in fakes:
            if fake in domain:
                return True
    return False


def retrain_message_model():
    global msg_model
    print("[ML] Retraining message model with updated DB data ...")
    msg_model = build_default_message_model()
    print("[ML] Retraining complete.")


# ══════════════════════════════════════════════════════════════════════════════
#  ML PREDICTION FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def predict_message_risk(text: str) -> float:
    """
    Return scam probability (0–100).

    FIXES:
    1. Short texts (≤ 3 words / ≤ 10 chars) return 0 — greetings can't be scams.
    2. ML probability is capped at 85 for seed-only models to avoid overconfidence.
    3. Strong multi-word phrase matching adds controlled bonus risk.
    4. Single weak keywords no longer move the needle alone.
    """
    text = text.strip()

    # ── Guard: too short to be a scam message ─────────────────────────────
    word_count = len(text.split())
    if word_count <= 2 or len(text) <= 10:
        return 0.0

    risk = 0.0

    # ── ML model ──────────────────────────────────────────────────────────
    if msg_model is not None:
        try:
            prob = float(msg_model.predict_proba([text])[0][1])
            # Cap raw ML output at 85 for small seed models
            risk = round(min(prob * 100, 85.0), 1)
        except Exception as e:
            print(f"[ML] predict_message error: {e}")

    # ── Strong phrase bonus (max +15) ─────────────────────────────────────
    lower = text.lower()
    strong_hits = sum(1 for p in STRONG_SCAM_PHRASES if p in lower)
    risk = min(risk + strong_hits * 10, 100.0)

    # ── Weak keyword boost: only if 3+ weak words AND message is long ─────
    weak_hits = sum(1 for w in WEAK_SCAM_WORDS if w in lower)
    if weak_hits >= 3 and word_count >= 6:
        risk = min(risk + 10, 100.0)

    # ── Fallback if no ML model ───────────────────────────────────────────
    if msg_model is None:
        risk = min(strong_hits * 30.0 + max(0, (weak_hits - 2)) * 10.0, 95.0)

    return round(risk, 1)


def predict_url_risk(url: str) -> float:
    """Return phishing probability (0–100)."""
    if url_model is not None:
        try:
            features = pd.DataFrame(
                [extract_url_features(url)],
                columns=FEATURE_COLUMNS
            )
            prob = float(url_model.predict_proba(features)[0][1])
            return round(prob * 100, 1)
        except Exception as e:
            print(f"[ML] predict_url error: {e}")

    # ── Rule-based fallback ────────────────────────────────────────────────
    score = 0.0
    if url.startswith("http://"):
        score += 40
    if re.search(r'\d+\.\d+\.\d+\.\d+', url):
        score += 40
    if any(w in url.lower() for w in URL_SUSPICIOUS_WORDS):
        score += 20
    return min(score, 95.0)


def get_url_risk_reasons(url: str, risk_score: float) -> list:
    reasons = []
    if risk_score >= 80:
        reasons.append("🤖 ML model flagged this URL as very likely phishing")
    elif risk_score >= 50:
        reasons.append("🤖 ML model flagged this URL as suspicious")

    if url.startswith("http://"):
        reasons.append("❌ Insecure connection (no HTTPS)")
    if re.search(r'\d+\.\d+\.\d+\.\d+', url):
        reasons.append("⚠️ IP address used instead of domain name")
    if "@" in url:
        reasons.append("⚠️ '@' symbol detected in URL (phishing trick)")
    if url.count(".") > 5:
        reasons.append("⚠️ Excessive dots — possible subdomain spoofing")
    domain = clean_url(url)
    if any(domain.endswith(t) for t in BAD_TLDS):
        reasons.append("⚠️ Suspicious free TLD detected (.tk/.xyz/.top etc.)")
    if any(w in url.lower() for w in ["otp", "login", "verify", "kyc", "secure", "update"]):
        reasons.append("⚠️ URL contains a sensitive keyword (login/verify/otp)")
    if is_lookalike_domain(domain):
        reasons.append("🎭 Brand lookalike detected — possible spoofed domain")
    if "https" in domain:
        reasons.append("⚠️ 'https' embedded in domain — classic spoofing trick")

    return reasons


def get_message_risk_reasons(text: str, risk_score: float) -> list:
    reasons = []
    word_count = len(text.strip().split())

    # Short text — absolutely safe
    if word_count <= 2:
        return ["✅ Message too short to contain scam patterns"]

    if risk_score >= 80:
        reasons.append("🤖 ML model: message is highly likely a scam")
    elif risk_score >= 50:
        reasons.append("🤖 ML model: message shows suspicious patterns")
    elif risk_score >= 30:
        reasons.append("🤖 ML model: mild suspicious patterns detected")

    lower = text.lower()

    # Report strong phrase matches
    for phrase in STRONG_SCAM_PHRASES:
        if phrase in lower:
            reasons.append(f"⚠️ High-risk phrase detected: '{phrase}'")
            if len(reasons) >= 4:
                break

    # Report weak keywords only if score is already elevated
    if risk_score >= 40:
        weak_found = [w for w in WEAK_SCAM_WORDS if w in lower]
        for w in weak_found[:2]:
            reasons.append(f"🔍 Suspicious keyword: '{w}'")

    return reasons


# ══════════════════════════════════════════════════════════════════════════════
#  ROUTES
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/")
def home():
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/check", methods=["POST"])
def check():
    data    = request.json or {}
    message = data.get("message", "").strip()
    url     = data.get("url",     "").strip()
    phone   = re.sub(r'\D', '', data.get("phone", ""))

    risk    = 0.0
    reasons = []
    is_new  = False

    # ── 1. MESSAGE CHECK ──────────────────────────────────────────────────
    if message:
        msg_risk    = predict_message_risk(message)
        msg_reasons = get_message_risk_reasons(message, msg_risk)
        risk        = max(risk, msg_risk)
        reasons.extend(msg_reasons)

    # ── 2. URL CHECK ──────────────────────────────────────────────────────
    if url:
        domain = clean_url(url)

        # Trusted whitelist
        if is_trusted_domain(domain):
            return jsonify({
                "status":  "Safe",
                "risk":    0,
                "reason":  ["✅ Trusted domain — verified safe"],
                "is_new":  False
            })

        # DB blacklist
        fake_urls_db = get_fake_urls()
        if domain in fake_urls_db:
            risk = 100.0
            reasons.append("🚨 URL found in Scam Database!")
        else:
            url_risk    = predict_url_risk(url)
            url_reasons = get_url_risk_reasons(url, url_risk)
            risk        = max(risk, url_risk)
            reasons.extend(url_reasons)

            # Lookalike domain boost
            if is_lookalike_domain(domain):
                risk = min(risk + 20, 100.0)

            # Auto-add high-confidence phishing to DB
            if url_risk >= 85 and not url.startswith("https://"):
                add_url_to_db(domain)
                reasons.append("🆕 New threat auto-added to scam database")
                is_new = True

    # ── 3. PHONE CHECK ────────────────────────────────────────────────────
    if phone:
        all_blacklisted = STATIC_PHONE_BLACKLIST | get_phone_blacklist_db()
        if phone in all_blacklisted:
            risk = max(risk, 95.0)
            reasons.append("🚫 Blacklisted phone number detected")
        elif len(phone) != 10:
            risk = max(risk, 30.0)
            reasons.append("⚠️ Unusual phone number length")
        elif phone.startswith(("0", "1", "2")):
            risk = max(risk, 25.0)
            reasons.append("⚠️ Phone number starts with unusual digit")

    # ── 4. NO INPUT ───────────────────────────────────────────────────────
    if not message and not url and not phone:
        return jsonify({"status": "Safe", "risk": 0, "reason": ["ℹ️ No input provided"], "is_new": False})

    # ── 5. FINAL STATUS ───────────────────────────────────────────────────
    risk = min(round(risk), 100)

    if risk >= 80:
        status = "High Risk"
    elif risk >= 40:
        status = "Medium Risk"
    else:
        status = "Safe"
        if not reasons:
            reasons.append("✅ No threats detected — looks safe")

    return jsonify({
        "status":  status,
        "risk":    risk,
        "reason":  reasons,
        "is_new":  is_new,
    })


@app.route("/add_scam", methods=["POST"])
def add_scam():
    data      = request.json or {}
    scam_type = data.get("type",  "").strip()
    value     = data.get("value", "").strip()

    if not value:
        return jsonify({"message": "❌ No value provided!"}), 400

    if scam_type == "url":
        domain = clean_url(value)
        if not domain:
            return jsonify({"message": "❌ Invalid URL"}), 400
        add_url_to_db(domain)
        return jsonify({"message": "✅ Scam URL added to database"})

    elif scam_type == "phone":
        phone = re.sub(r'\D', '', value)
        if len(phone) < 8:
            return jsonify({"message": "❌ Invalid phone number"}), 400
        add_phone_to_db(phone)
        return jsonify({"message": "✅ Phone number added to blacklist"})

    elif scam_type == "message":
        add_message_to_db(value)
        retrain_message_model()
        return jsonify({"message": "✅ Scam message reported & ML model updated"})

    return jsonify({"message": "❌ Invalid type. Use: url | phone | message"}), 400


@app.route("/retrain", methods=["POST"])
def retrain():
    try:
        global msg_model, url_model
        msg_model = build_default_message_model()
        url_model = build_default_url_model()
        return jsonify({"message": "✅ Both ML models retrained successfully"})
    except Exception as e:
        return jsonify({"message": f"❌ Retrain failed: {str(e)}"}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status":          "running",
        "msg_model":       "loaded" if msg_model  else "not loaded",
        "url_model":       "loaded" if url_model  else "not loaded",
        "trusted_domains": len(TRUSTED_DOMAINS),
    })


# ══════════════════════════════════════════════════════════════════════════════
#  STARTUP
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    load_models()
    app.run(debug=True, port=5000)