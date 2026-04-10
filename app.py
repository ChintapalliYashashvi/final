# app.py
import os
import traceback
import json
import urllib.parse
from datetime import datetime

import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
import PyPDF2

from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.security import generate_password_hash, check_password_hash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from flask_mail import Mail, Message


# ============================================================
# CONFIG
# ============================================================
BASE_DIR           = os.path.abspath(os.path.dirname(__file__))
MODEL_DIR          = os.path.join(BASE_DIR, "models")
MODEL_PATH         = os.path.join(MODEL_DIR, "malware_dnn.h5")
SCALER_PATH        = os.path.join(MODEL_DIR, "scaler.pkl")
FEATURE_COLS_PATH  = os.path.join(MODEL_DIR, "feature_cols.pkl")
LABEL_ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")
UPLOAD_FOLDER      = os.path.join(BASE_DIR, "static", "uploads")
ALLOWED_EXTENSIONS = {"csv"}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ============================================================
# APP INIT
# ============================================================
app = Flask(__name__)
app.config["SECRET_KEY"]                  = "cybershield-secret-change-in-production"
app.config["UPLOAD_FOLDER"]               = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"]          = 200 * 1024 * 1024
app.config["MAX_FORM_MEMORY_SIZE"]        = 200 * 1024 * 1024
app.config["SQLALCHEMY_DATABASE_URI"]     = "sqlite:///" + os.path.join(BASE_DIR, "users.db")
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

# ---------------------------------------------------------------
# MAIL CONFIG — replace the three lines marked CHANGE THIS
# How to get Gmail App Password:
#   Google Account → Security → 2-Step Verification → App Passwords
#   Select "Mail" → Generate → copy the 16-character password
# ---------------------------------------------------------------
app.config["MAIL_SERVER"]         = "smtp.gmail.com"
app.config["MAIL_PORT"]           = 587
app.config["MAIL_USE_TLS"]        = True
app.config["MAIL_USERNAME"]       = "dnsahithya@gmail.com"        # CHANGE THIS
app.config["MAIL_PASSWORD"]       = "bghhccpyljcijlfx"    # CHANGE THIS
app.config["MAIL_DEFAULT_SENDER"] = ("CyberShield AI", "dnsahithya@gmail.com")  # CHANGE THIS


# ============================================================
# EXTENSIONS
# ============================================================
db            = SQLAlchemy(app)
login_manager = LoginManager(app)
mail          = Mail(app)

login_manager.login_view             = "login"
login_manager.login_message          = "Please login to access this page."
login_manager.login_message_category = "warning"


# ============================================================
# USER MODEL
# ============================================================
class User(UserMixin, db.Model):
    id            = db.Column(db.Integer, primary_key=True)
    name          = db.Column(db.String(100), nullable=False)
    email         = db.Column(db.String(150), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    created_at    = db.Column(db.DateTime, default=datetime.utcnow)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


with app.app_context():
    db.create_all()   # creates users.db automatically on first run


# ============================================================
# LOAD MODEL
# ============================================================
def load_artifacts():
    for p in [MODEL_PATH, SCALER_PATH, FEATURE_COLS_PATH]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing required artifact: {p}")
    model        = tf.keras.models.load_model(MODEL_PATH)
    scaler       = joblib.load(SCALER_PATH)
    feature_cols = joblib.load(FEATURE_COLS_PATH)
    label_encoder = None
    if os.path.exists(LABEL_ENCODER_PATH):
        label_encoder = joblib.load(LABEL_ENCODER_PATH)
    return model, scaler, feature_cols, label_encoder


MODEL, SCALER, FEATURE_COLS, LABEL_ENCODER = load_artifacts()


# ============================================================
# MANUAL FEATURES
# ============================================================
MANUAL_FEATURES = [
    "millisecond", "state", "usage_counter", "prio", "static_prio",
    "normal_prio", "policy", "vm_pgoff", "vm_truncate_count", "task_size",
    "cached_hole_size", "free_area_cache", "mm_users", "map_count",
    "hiwater_rss", "total_vm", "shared_vm", "exec_vm", "reserved_vm",
    "nr_ptes", "end_data", "last_interval", "nvcsw", "nivcsw", "min_flt",
    "maj_flt", "fs_excl_counter", "lock", "utime", "stime", "gtime",
    "cgtime", "signal_nvcsw"
]


# ============================================================
# HELPERS
# ============================================================
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def safe_int(value, default=0):
    try:
        return int(value)
    except Exception:
        return default

def prepare_features(input_df):
    df = input_df.copy()
    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0
    df = df[FEATURE_COLS]
    df = df.apply(pd.to_numeric, errors="coerce").fillna(0)
    return df

def predict_with_confidence(input_df):
    features_df = prepare_features(input_df)
    x_scaled    = SCALER.transform(features_df)
    probs       = MODEL.predict(x_scaled, verbose=0)

    if probs.ndim == 2 and probs.shape[1] == 1:
        p_malware  = float(probs[0][0])
        pred_class = 1 if p_malware >= 0.5 else 0
        confidence = p_malware if pred_class == 1 else (1 - p_malware)
        label      = "Malware" if pred_class == 1 else "Benign"
        details    = {"mode": "binary", "p_malware": p_malware, "threshold": 0.5}
        return label, confidence, details

    pred_idx   = int(np.argmax(probs[0]))
    confidence = float(np.max(probs[0]))
    label      = str(LABEL_ENCODER.inverse_transform([pred_idx])[0]) if LABEL_ENCODER else f"Class_{pred_idx}"
    details    = {"mode": "multiclass", "pred_index": pred_idx,
                  "probabilities": [float(x) for x in probs[0].tolist()]}
    return label, confidence, details

def detect_malicious_url(url):
    suspicious_words = ["login", "verify", "secure", "account", "bank", "update", "password", "confirm"]
    score = sum(word in url.lower() for word in suspicious_words)
    if len(url) > 75:  score += 1
    if url.count('.') > 3: score += 1
    return ("Malicious", 0.9) if score >= 2 else ("Benign", 0.8)

def detect_pdf_malware(filepath):
    suspicious_keywords = ["/JavaScript", "/JS", "/OpenAction", "/AA", "/Launch", "/EmbeddedFile"]
    found = []
    with open(filepath, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            text = page.extract_text() or ""
            for kw in suspicious_keywords:
                if kw.lower() in text.lower():
                    found.append(kw)
    return ("Malicious", 0.9) if found else ("Benign", 0.85)

def send_alert_email(user_email, user_name, filename, label, confidence_pct, scan_type):
    """Send scan result to user email. Never crashes the app if email fails."""
    try:
        is_bad  = label in ("Malware", "Malicious")
        subject = (f"🚨 ALERT: {label} Detected — CyberShield"
                   if is_bad else f"✅ Scan Clear: {filename} is {label} — CyberShield")
        body = f"""Hello {user_name},

Your CyberShield scan has completed.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📄 File / Target : {filename}
🔍 Scan Type     : {scan_type}
🏷️  Result        : {label}
📊 Confidence    : {confidence_pct}%
⏰ Scanned At    : {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━

{"⚠️  WARNING: This appears MALICIOUS. Do NOT open or execute it." if is_bad else "✅ This file/URL appears safe."}

Stay protected,
CyberShield Security Team"""
        msg = Message(subject=subject, recipients=[user_email], body=body)
        mail.send(msg)
        print(f"[EMAIL] Alert sent → {user_email}")
    except Exception as e:
        print(f"[EMAIL ERROR] {e}")


# ============================================================
# ERROR HANDLER
# ============================================================
@app.errorhandler(RequestEntityTooLarge)
def handle_413(e):
    flash("Upload too large (413). Try a smaller file or use Manual Entry.", "danger")
    return redirect(url_for("prediction"))


# ============================================================
# AUTH ROUTES
# ============================================================

@app.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("index"))

    if request.method == "POST":
        name     = request.form.get("name", "").strip()
        email    = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm  = request.form.get("confirm_password", "")

        if not name or not email or not password:
            flash("All fields are required.", "danger")
            return render_template("register.html")
        if password != confirm:
            flash("Passwords do not match.", "danger")
            return render_template("register.html")
        if len(password) < 6:
            flash("Password must be at least 6 characters.", "danger")
            return render_template("register.html")
        if User.query.filter_by(email=email).first():
            flash("Email already registered. Please login.", "warning")
            return redirect(url_for("login"))

        user = User(name=name, email=email)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()
        flash("Registration successful! Please login.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("index"))

    if request.method == "POST":
        email    = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        remember = request.form.get("remember") == "on"

        user = User.query.filter_by(email=email).first()
        if user and user.check_password(password):
            login_user(user, remember=remember)
            flash(f"Welcome back, {user.name}! 👋", "success")
            next_page = request.args.get("next")
            return redirect(next_page or url_for("index"))
        flash("Invalid email or password.", "danger")

    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():
    logout_user()
    flash("You have been logged out.", "info")
    return redirect(url_for("login"))


# ============================================================
# MAIN ROUTES  (protected)
# ============================================================

@app.route("/")
@login_required
def index():
    return render_template("index.html")


@app.route("/prediction", methods=["GET"])
@login_required
def prediction():
    return render_template("prediction.html")


@app.route("/health")
def health():
    return {"status": "ok", "model_loaded": True}


# ============================================================
# CSV PREDICTION
# ============================================================
@app.route("/predict", methods=["POST"])
@login_required
def predict():
    try:
        if "file" not in request.files:
            flash("No file part found in request.", "danger")
            return redirect(url_for("prediction"))

        file = request.files["file"]
        if file.filename == "":
            flash("No file selected.", "danger")
            return redirect(url_for("prediction"))
        if not allowed_file(file.filename):
            flash("Invalid file type. Please upload a .csv file only.", "danger")
            return redirect(url_for("prediction"))

        row_index = safe_int(request.form.get("row_index", 0), 0)
        if row_index < 0:
            row_index = 0

        filename  = secure_filename(file.filename)
        save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(save_path)

        df = pd.read_csv(save_path)
        if df.shape[0] == 0:
            flash("Uploaded CSV is empty.", "danger")
            return redirect(url_for("prediction"))
        if row_index >= len(df):
            flash(f"Row index out of range. CSV has {len(df)} rows (max index {len(df)-1}).", "danger")
            return redirect(url_for("prediction"))

        sample = df.iloc[[row_index]].copy()
        predicted_label, confidence, details = predict_with_confidence(sample)
        confidence_pct = round(confidence * 100, 2)

        send_alert_email(current_user.email, current_user.name,
                         f"{filename} (row {row_index})", predicted_label,
                         confidence_pct, "CSV File Scan")

        return render_template("result.html",
                               filename=f"{filename} (row {row_index})",
                               predicted_label=predicted_label,
                               confidence=confidence,
                               confidence_pct=confidence_pct,
                               details=details,
                               input_data=sample.to_dict(orient="records")[0])

    except RequestEntityTooLarge:
        raise
    except Exception as e:
        print("❌ CSV Prediction error:", str(e))
        traceback.print_exc()
        flash(f"Prediction failed: {str(e)}", "danger")
        return redirect(url_for("prediction"))


# ============================================================
# MANUAL PREDICTION
# ============================================================
@app.route("/predict_manual", methods=["POST"])
@login_required
def predict_manual():
    try:
        payload = {}
        for f in MANUAL_FEATURES:
            raw = request.form.get(f, "").strip()
            payload[f] = float(raw) if raw else 0

        sample_df = pd.DataFrame([payload])
        predicted_label, confidence, details = predict_with_confidence(sample_df)
        confidence_pct = round(confidence * 100, 2)

        send_alert_email(current_user.email, current_user.name,
                         "Manual Input", predicted_label,
                         confidence_pct, "Manual Feature Scan")

        return render_template("result.html",
                               filename="Manual Input",
                               predicted_label=predicted_label,
                               confidence=confidence,
                               confidence_pct=confidence_pct,
                               details=details,
                               input_data=payload)

    except Exception as e:
        print("❌ Manual Prediction error:", str(e))
        traceback.print_exc()
        flash(f"Manual prediction failed: {str(e)}", "danger")
        return redirect(url_for("prediction"))


# ============================================================
# URL SCAN
# ============================================================
@app.route("/check_url", methods=["POST"])
@login_required
def check_url():
    url            = request.form.get("url", "")
    label, confidence = detect_malicious_url(url)
    confidence_pct = round(confidence * 100, 2)

    send_alert_email(current_user.email, current_user.name,
                     url, label, confidence_pct, "URL Scan")

    return render_template("result.html",
                           filename=url,
                           predicted_label=label,
                           confidence=confidence,
                           confidence_pct=confidence_pct,
                           details={"mode": "url"},
                           input_data={})


# ============================================================
# PDF SCAN
# ============================================================
@app.route("/scan_pdf", methods=["POST"])
@login_required
def scan_pdf():
    file = request.files.get("pdf")
    if file is None or file.filename == "":
        flash("No PDF uploaded.", "danger")
        return redirect(url_for("prediction"))

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    label, confidence = detect_pdf_malware(filepath)
    confidence_pct    = round(confidence * 100, 2)

    send_alert_email(current_user.email, current_user.name,
                     filename, label, confidence_pct, "PDF Scan")

    return render_template("result.html",
                           filename=filename,
                           predicted_label=label,
                           confidence=confidence,
                           confidence_pct=confidence_pct,
                           details={"mode": "pdf"},
                           input_data={})


# ============================================================
# RUN
# ============================================================
if __name__ == "__main__":
    app.run(host="0.0.0.0",port=5000)