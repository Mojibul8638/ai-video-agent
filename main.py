import os
import json
import uuid
import httpx
import edge_tts
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from google import genai

app = FastAPI(title="AI Video Agent Studio")

os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
BOT_TOKEN = os.environ.get("BOT_TOKEN", "").strip()
JOBS_FILE = "jobs.json"


def load_jobs():
    if not os.path.exists(JOBS_FILE):
        return []
    try:
        with open(JOBS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def save_jobs(jobs):
    with open(JOBS_FILE, "w", encoding="utf-8") as f:
        json.dump(jobs, f, ensure_ascii=False, indent=2)


def ask_gemini(prompt: str) -> str:
    if not GEMINI_API_KEY:
        return "ERROR: GEMINI_API_KEY Render ke Environment tab mein set nahi hai!"

    clients_to_try = [
        genai.Client(api_key=GEMINI_API_KEY, http_options={"api_version": "v1beta"}),
        genai.Client(api_key=GEMINI_API_KEY),
        genai.Client(vertexai=True, api_key=GEMINI_API_KEY),
    ]

    models_to_try = [
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-3-flash-preview",
        "gemini-2.0-flash",
    ]
    errors = []

    for client in clients_to_try:
        for model_name in models_to_try:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                if response and response.text:
                    return response.text
            except Exception as e:
                errors.append(f"{model_name}: {str(e)}")

        try:
            available = list(client.models.list())
            candidates = [
                m.name for m in available
                if "gemini" in m.name.lower()
                and "embedding" not in m.name.lower()
                and "imagen" not in m.name.lower()
                and "veo" not in m.name.lower()
            ]
            candidates.sort(key=lambda x: (0 if "flash" in x.lower() else 1))
            for m_name in candidates[:5]:
                try:
                    response = client.models.generate_content(
                        model=m_name,
                        contents=prompt,
                    )
                    if response and response.text:
                        return response.text
                except Exception as e:
                    errors.append(f"{m_name}: {str(e)}")
        except Exception as e:
            errors.append(f"list: {str(e)}")

    first_err = errors[0] if errors else "Unknown error"
    return f"AI Error: {first_err}"


class LongVideoRequest(BaseModel):
    topic: str
    duration: str = "5 Minutes (Long Video)"
    voice: str = "hi-IN-MadhurNeural"
    style: str = "3D Animation Style"


class EditRequest(BaseModel):
    command: str
    aspect_ratio: str = "9:16 (Reels / Shorts)"


class ChatRequest(BaseModel):
    message: str
    platform: str = "Chrome WebApp"


@app.get("/", response_class=HTMLResponse)
async def serve_webapp():
    with open("index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.post("/api/long-video")
async def create_long_video(req: LongVideoRequest):
    prompt = f"""
    Tum ek professional AI Video Director ho.
    Topic: {req.topic}
    Target Duration: {req.duration}
    Visual Style: {req.style}

    Is topic par ek engaging video script banao.
    1. Pehle ek catchy Title do.
    2. Phir 5 se 8 scenes mein tod kar har scene ka [Visual Prompt] aur [Narration] likho.
    3. Aakhir mein ek clean section 'FULL_VOICEOVER:' likho jisme sirf bolne wala natural script ho (bina kisi bracket ya stage direction ke) taaki AI voiceover ban sake.
    """
    ai_output = ask_gemini(prompt)

    audio_url = None
    if not ai_output.startswith("ERROR:") and not ai_output.startswith("AI Error:"):
        voice_text = ai_output
        if "FULL_VOICEOVER:" in ai_output:
            voice_text = ai_output.split("FULL_VOICEOVER:")[-1].strip()
        voice_text = voice_text[:1500]

        audio_filename = f"voice_{uuid.uuid4().hex[:8]}.mp3"
        audio_path = os.path.join("static", audio_filename)

        try:
            communicate = edge_tts.Communicate(voice_text, req.voice)
            await communicate.save(audio_path)
            audio_url = f"/static/{audio_filename}"
        except Exception:
            audio_url = None

    job_id = uuid.uuid4().hex[:8]
    jobs = load_jobs()
    jobs.insert(0, {
        "id": job_id,
        "type": "long_video",
        "topic": req.topic,
        "duration": req.duration,
        "style": req.style,
        "voice": req.voice,
        "script": ai_output,
        "audio_url": audio_url,
        "status": "Queued for Colab GPU Render",
        "video_url": None
    })
    save_jobs(jobs)

    return {
        "status": "success",
        "job_id": job_id,
        "script": ai_output,
        "audio_url": audio_url
    }


@app.post("/api/edit-command")
async def create_edit_job(req: EditRequest):
    prompt = f"""
    User video editing command: "{req.command}"
    Target Format: {req.aspect_ratio}
    Ek professional FFmpeg + AI editing action plan banao (step-by-step short points mein) jo is video par apply hoga.
    """
    plan = ask_gemini(prompt)
    job_id = uuid.uuid4().hex[:8]
    jobs = load_jobs()
    jobs.insert(0, {
        "id": job_id,
        "type": "video_edit",
        "topic": req.command,
        "aspect_ratio": req.aspect_ratio,
        "plan": plan,
        "status": "Queued for FFmpeg Worker",
        "video_url": None
    })
    save_jobs(jobs)

    return {"status": "success", "job_id": job_id, "plan": plan}


@app.post("/api/agent-chat")
async def omnichannel_chat(req: ChatRequest):
    prompt = f"""
    Tum ek Omnichannel AI Video & Social Media Agent ho jo Chrome WebApp, Telegram, WhatsApp, aur Instagram se juda hai.
    Current Platform: {req.platform}
    User Message: {req.message}
    Helpful, friendly, aur action-oriented jawab do.
    """
    reply = ask_gemini(prompt)
    return {"reply": reply}


@app.get("/api/jobs")
async def get_jobs():
    return {"jobs": load_jobs()}


@app.post("/api/jobs/{job_id}/complete")
async def complete_job(job_id: str, request: Request):
    data = await request.json()
    jobs = load_jobs()
    for job in jobs:
        if job["id"] == job_id:
            job["status"] = "Completed"
            job["video_url"] = data.get("video_url")
    save_jobs(jobs)
    return {"status": "updated"}


@app.post("/webhook/telegram")
async def telegram_webhook(request: Request):
    data = await request.json()
    if "message" in data and "text" in data["message"]:
        chat_id = data["message"]["chat"]["id"]
        user_text = data["message"]["text"]
        reply = ask_gemini(f"Tum ek AI Video Studio Bot ho. User ne Telegram par likha: {user_text}")
        if BOT_TOKEN:
            async with httpx.AsyncClient() as client:
                await client.post(
                    f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
                    json={"chat_id": chat_id, "text": reply}
                )
    return {"ok": True}
    
