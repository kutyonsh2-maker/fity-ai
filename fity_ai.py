import os
import uuid
import json
import time
import shutil
import random
import string
import smtplib
from email.mime.text import MIMEText
from datetime import datetime, timedelta
from functools import wraps
from flask import (Flask, render_template, request, jsonify,
                   send_from_directory, session, redirect, url_for)

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "fity-ai-dev-key-change-in-prod")
app.permanent_session_lifetime = timedelta(days=30)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
AVATARS_DIR = os.path.join(UPLOAD_DIR, "avatars")
USERS_FILE = os.path.join(BASE_DIR, "users.json")
CODES_FILE = os.path.join(BASE_DIR, "codes.json")
GALLERY_FILE = os.path.join(BASE_DIR, "gallery.json")
USAGE_FILE = os.path.join(BASE_DIR, "usage.json")

for d in [UPLOAD_DIR, AVATARS_DIR]:
    os.makedirs(d, exist_ok=True)

MAX_GPU_WITH_TOKEN = 300
MAX_GPU_NO_TOKEN = 120
HF_SPACES = [
    "Lightricks/ltx-video-distilled",
    "THUDM/CogVideoX-5B-Space",
    "multimodalart/LTX-2",
]

HF_TOKEN = os.environ.get("HF_TOKEN", "")
SMTP_EMAIL = os.environ.get("SMTP_EMAIL", "")
SMTP_PASSWORD = os.environ.get("SMTP_PASSWORD", "")

try:
    if not HF_TOKEN:
        from config import HF_TOKEN as _t
        HF_TOKEN = _t
    if not SMTP_EMAIL:
        from config import SMTP_EMAIL as _e, SMTP_PASSWORD as _p
        SMTP_EMAIL = _e
        SMTP_PASSWORD = _p
except ImportError:
    pass

SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587


def load_json(path, default=None):
    if default is None:
        default = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            if request.path.startswith("/api/"):
                return jsonify({"error": "Войдите в аккаунт"}), 401
            return redirect(url_for("login_page"))
        return f(*args, **kwargs)
    return decorated


def get_user(user_id):
    users = load_json(USERS_FILE)
    return users.get(user_id)


def get_user_by_email(email):
    users = load_json(USERS_FILE)
    for uid, u in users.items():
        if u.get("email") == email:
            return uid, u
    return None, None


def generate_code():
    return "".join(random.choices(string.digits, k=6))


def send_email_code(to_email, code):
    if not SMTP_EMAIL or not SMTP_PASSWORD:
        print(f"[DEV] Код для {to_email}: {code}")
        return True
    try:
        msg = MIMEText(f"Ваш код подтверждения: {code}\n\nFity AI")
        msg["Subject"] = "Fity AI — Код подтверждения"
        msg["From"] = SMTP_EMAIL
        msg["To"] = to_email
        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()
        server.login(SMTP_EMAIL, SMTP_PASSWORD)
        server.sendmail(SMTP_EMAIL, to_email, msg.as_string())
        server.quit()
        return True
    except Exception as e:
        print(f"Ошибка отправки email: {e}")
        print(f"[DEV] Код для {to_email}: {code}")
        return True


def get_today_usage(user_id):
    usage = load_json(USAGE_FILE)
    today = datetime.now().strftime("%Y-%m-%d")
    key = f"{user_id}_{today}"
    entries = usage.get(key, [])
    total = sum(e.get("gpu_seconds", 0) for e in entries)
    return total, len(entries)


def record_usage(user_id, gpu_seconds):
    usage = load_json(USAGE_FILE)
    today = datetime.now().strftime("%Y-%m-%d")
    key = f"{user_id}_{today}"
    if key not in usage:
        usage[key] = []
    usage[key].append({"gpu_seconds": gpu_seconds, "time": time.time()})
    cutoff = (datetime.now() - timedelta(days=3)).strftime("%Y-%m-%d")
    usage = {k: v for k, v in usage.items() if k.split("_")[-1] >= cutoff}
    save_json(USAGE_FILE, usage)


def get_quota(user_id):
    has_token = bool(HF_TOKEN)
    max_sec = MAX_GPU_WITH_TOKEN if has_token else MAX_GPU_NO_TOKEN
    used, count = get_today_usage(user_id)
    remaining = max(0, max_sec - used)
    return {"used": used, "max": max_sec, "remaining": remaining,
            "generations": count, "has_token": has_token,
            "percent": min(100, int(used / max_sec * 100)) if max_sec > 0 else 100}


def try_generate_text(prompt, duration=2):
    last_error = None
    for space in HF_SPACES:
        try:
            from gradio_client import Client
            kwargs = {"token": HF_TOKEN} if HF_TOKEN else {}
            client = Client(space, **kwargs)
            if "Lightricks" in space or "LTX" in space:
                result = client.predict(
                    prompt=prompt,
                    negative_prompt="worst quality, blurry, distorted",
                    input_image_filepath=None,
                    input_video_filepath=None,
                    height_ui=480, width_ui=704,
                    mode="text-to-video",
                    duration_ui=min(duration, 6),
                    ui_frames_to_use=9, seed_ui=42,
                    randomize_seed=True, ui_guidance_scale=3.0,
                    improve_texture_flag=True,
                    api_name="/text_to_video",
                )
                vi = result[0] if isinstance(result, tuple) else result
                if isinstance(vi, dict) and "video" in vi:
                    return vi["video"], space
                elif isinstance(vi, str) and os.path.exists(vi):
                    return vi, space
            elif "CogVideoX" in space:
                result = client.predict(
                    prompt=prompt, num_inference_steps=50,
                    guidance_scale=6.0, api_name="/predict",
                )
                if isinstance(result, str) and os.path.exists(result):
                    return result, space
                elif isinstance(result, tuple) and result:
                    p = result[0]
                    if isinstance(p, str) and os.path.exists(p):
                        return p, space
        except Exception as e:
            last_error = str(e)
            continue
    raise Exception(f"Модели недоступны: {last_error}")


def try_generate_image(image_path, prompt, duration=2):
    last_error = None
    for space in HF_SPACES:
        try:
            from gradio_client import Client, handle_file
            kwargs = {"token": HF_TOKEN} if HF_TOKEN else {}
            client = Client(space, **kwargs)
            if "Lightricks" in space or "LTX" in space:
                result = client.predict(
                    prompt=prompt,
                    negative_prompt="worst quality, blurry, distorted",
                    input_image_filepath=handle_file(image_path),
                    input_video_filepath=None,
                    height_ui=480, width_ui=704,
                    mode="image-to-video",
                    duration_ui=min(duration, 6),
                    ui_frames_to_use=9, seed_ui=42,
                    randomize_seed=True, ui_guidance_scale=3.0,
                    improve_texture_flag=True,
                    api_name="/image_to_video",
                )
                vi = result[0] if isinstance(result, tuple) else result
                if isinstance(vi, dict) and "video" in vi:
                    return vi["video"], space
                elif isinstance(vi, str) and os.path.exists(vi):
                    return vi, space
        except Exception as e:
            last_error = str(e)
            continue
    raise Exception(f"Модели недоступны: {last_error}")


@app.route("/register", methods=["GET", "POST"])
def register_page():
    if request.method == "POST":
        data = request.get_json()
        email = data.get("email", "").strip().lower()
        name = data.get("name", "").strip()
        if not email or "@" not in email:
            return jsonify({"error": "Некорректный email"})
        if not name or len(name) < 2:
            return jsonify({"error": "Имя минимум 2 символа"})
        uid, _ = get_user_by_email(email)
        if uid:
            return jsonify({"error": "Email уже зарегистрирован"})
        code = generate_code()
        codes = load_json(CODES_FILE)
        codes[email] = {"code": code, "name": name, "time": time.time()}
        save_json(CODES_FILE, codes)
        send_email_code(email, code)
        session["pending_email"] = email
        session["pending_name"] = name
        return jsonify({"ok": True, "message": "Код отправлен"})
    return render_template("register.html")


@app.route("/verify", methods=["GET", "POST"])
def verify_page():
    if "pending_email" not in session:
        return redirect(url_for("register_page"))
    if request.method == "POST":
        data = request.get_json()
        code = data.get("code", "").strip()
        email = session["pending_email"]
        name = session["pending_name"]
        codes = load_json(CODES_FILE)
        stored = codes.get(email)
        if not stored or stored["code"] != code:
            return jsonify({"error": "Неверный код"})
        if time.time() - stored.get("time", 0) > 600:
            return jsonify({"error": "Код истёк (10 мин)"})
        users = load_json(USERS_FILE)
        uid = uuid.uuid4().hex[:12]
        users[uid] = {
            "email": email, "name": name,
            "avatar": "", "created": time.time(),
        }
        save_json(USERS_FILE, users)
        del codes[email]
        save_json(CODES_FILE, codes)
        session.pop("pending_email", None)
        session.pop("pending_name", None)
        session["user_id"] = uid
        session.permanent = True
        return jsonify({"ok": True})
    return render_template("verify.html")


@app.route("/login", methods=["GET", "POST"])
def login_page():
    if request.method == "POST":
        data = request.get_json()
        email = data.get("email", "").strip().lower()
        if not email or "@" not in email:
            return jsonify({"error": "Некорректный email"})
        uid, user = get_user_by_email(email)
        if not uid:
            return jsonify({"error": "Аккаунт не найден. Зарегистрируйтесь."})
        code = generate_code()
        codes = load_json(CODES_FILE)
        codes[email] = {"code": code, "time": time.time()}
        save_json(CODES_FILE, codes)
        send_email_code(email, code)
        session["login_email"] = email
        return jsonify({"ok": True, "message": "Код отправлен"})
    return render_template("login.html")


@app.route("/login-verify", methods=["GET", "POST"])
def login_verify_page():
    if "login_email" not in session:
        return redirect(url_for("login_page"))
    if request.method == "POST":
        data = request.get_json()
        code = data.get("code", "").strip()
        email = session["login_email"]
        codes = load_json(CODES_FILE)
        stored = codes.get(email)
        if not stored or stored["code"] != code:
            return jsonify({"error": "Неверный код"})
        uid, _ = get_user_by_email(email)
        del codes[email]
        save_json(CODES_FILE, codes)
        session.pop("login_email", None)
        session["user_id"] = uid
        session.permanent = True
        return jsonify({"ok": True})
    return render_template("login_verify.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("home"))


@app.route("/profile")
@login_required
def profile_page():
    user = get_user(session["user_id"])
    return render_template("profile.html", user=user, user_id=session["user_id"])


@app.route("/api/profile", methods=["POST"])
@login_required
def api_update_profile():
    data = request.get_json()
    users = load_json(USERS_FILE)
    uid = session["user_id"]
    if uid not in users:
        return jsonify({"error": "Аккаунт не найден"})
    if "name" in data:
        name = data["name"].strip()
        if len(name) >= 2:
            users[uid]["name"] = name
    save_json(USERS_FILE, users)
    return jsonify({"ok": True})


@app.route("/api/avatar", methods=["POST"])
@login_required
def api_upload_avatar():
    image = request.files.get("avatar")
    if not image:
        return jsonify({"error": "Нет файла"})
    ext = image.filename.rsplit(".", 1)[-1].lower() if "." in image.filename else "png"
    fname = f"{session['user_id']}.{ext}"
    path = os.path.join(AVATARS_DIR, fname)
    image.save(path)
    users = load_json(USERS_FILE)
    users[session["user_id"]]["avatar"] = f"/uploads/avatars/{fname}"
    save_json(USERS_FILE, users)
    return jsonify({"ok": True, "avatar": f"/uploads/avatars/{fname}"})


@app.route("/")
def home():
    quota = None
    if "user_id" in session:
        quota = get_quota(session["user_id"])
    user = get_user(session["user_id"]) if "user_id" in session else None
    return render_template("home.html", user=user, quota=quota)


@app.route("/image")
def image_page():
    quota = None
    if "user_id" in session:
        quota = get_quota(session["user_id"])
    user = get_user(session["user_id"]) if "user_id" in session else None
    return render_template("image.html", user=user, quota=quota)


@app.route("/gallery")
def gallery_page():
    items = load_json(GALLERY_FILE, [])
    user = get_user(session["user_id"]) if "user_id" in session else None
    return render_template("gallery.html", items=items, user=user)


@app.route("/uploads/<path:filename>")
def serve_upload(filename):
    return send_from_directory(UPLOAD_DIR, filename)


@app.route("/api/quota")
@login_required
def api_quota():
    return jsonify(get_quota(session["user_id"]))


@app.route("/api/generate-text", methods=["POST"])
@login_required
def api_text():
    user_id = session["user_id"]
    q = get_quota(user_id)
    if q["remaining"] <= 0:
        return jsonify({"error": "Квота GPU исчерпана на сегодня"})

    data = request.get_json()
    prompt = data.get("prompt", "A cat playing piano")
    dur = int(data.get("duration", "4 сек").split()[0])
    dur = min(max(dur, 2), 6)

    vid_id = uuid.uuid4().hex[:8]
    vid_path = os.path.join(UPLOAD_DIR, f"{vid_id}.mp4")

    gen_start = time.time()
    try:
        src, model = try_generate_text(prompt, duration=dur)
        gen_time = int(time.time() - gen_start)
        record_usage(user_id, gen_time)
        if src and os.path.exists(src):
            shutil.copy2(src, vid_path)
        else:
            return jsonify({"error": "Видео не найдено"})
    except Exception as e:
        record_usage(user_id, int(time.time() - gen_start))
        return jsonify({"error": str(e)})

    gallery = load_json(GALLERY_FILE, [])
    gallery.append({
        "id": vid_id, "title": f"Text #{len(gallery)+1}",
        "prompt": prompt, "style": model, "type": "text",
        "video": f"{vid_id}.mp4", "time": time.time(),
        "user_id": user_id,
    })
    save_json(GALLERY_FILE, gallery)
    return jsonify({"video_url": f"/uploads/{vid_id}.mp4", "id": vid_id,
                    "quota": get_quota(user_id)})


@app.route("/api/generate-image", methods=["POST"])
@login_required
def api_image():
    user_id = session["user_id"]
    q = get_quota(user_id)
    if q["remaining"] <= 0:
        return jsonify({"error": "Квота GPU исчерпана на сегодня"})

    prompt = request.form.get("prompt", "Animate this image")
    dur = int(request.form.get("duration", "4 сек").split()[0])
    dur = min(max(dur, 2), 6)

    image = request.files.get("image")
    if not image:
        return jsonify({"error": "Загрузите изображение"})

    ext = image.filename.rsplit(".", 1)[-1].lower() if "." in image.filename else "png"
    img_name = f"{uuid.uuid4().hex[:8]}.{ext}"
    img_path = os.path.join(UPLOAD_DIR, img_name)
    image.save(img_path)

    vid_id = uuid.uuid4().hex[:8]
    vid_path = os.path.join(UPLOAD_DIR, f"{vid_id}.mp4")

    gen_start = time.time()
    try:
        src, model = try_generate_image(img_path, prompt, duration=dur)
        gen_time = int(time.time() - gen_start)
        record_usage(user_id, gen_time)
        if src and os.path.exists(src):
            shutil.copy2(src, vid_path)
        else:
            return jsonify({"error": "Видео не найдено"})
    except Exception as e:
        record_usage(user_id, int(time.time() - gen_start))
        return jsonify({"error": str(e)})

    gallery = load_json(GALLERY_FILE, [])
    gallery.append({
        "id": vid_id, "title": f"Image #{len(gallery)+1}",
        "prompt": prompt, "style": model, "type": "image",
        "video": f"{vid_id}.mp4", "time": time.time(),
        "user_id": user_id,
    })
    save_json(GALLERY_FILE, gallery)
    return jsonify({"video_url": f"/uploads/{vid_id}.mp4", "id": vid_id,
                    "quota": get_quota(user_id)})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    email_status = f"Email: {SMTP_EMAIL}" if SMTP_EMAIL else "Email: в консоли (без SMTP)"
    hf_status = "HF Token: OK" if HF_TOKEN else "HF Token: НЕТ"
    print("=" * 50)
    print("  Fity AI")
    print(f"  {email_status}")
    print(f"  {hf_status}")
    print(f"  http://localhost:{port}")
    print("=" * 50)
    app.run(debug=False, host="0.0.0.0", port=port)
