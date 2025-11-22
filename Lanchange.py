"""
Therapeutic ASR API – English + Kiswahili dynamic model switching
Author: Collins Kipkoech
"""

import os, tempfile, modal, torch, numpy as np, gc, librosa, soundfile as sf
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from transformers import pipeline

# ----------------------------- Modal setup -----------------------------
app = modal.App("whisper-transcribe-fastapi-gpu")

image = (
    modal.Image.debian_slim()
    .apt_install("ffmpeg")
    .pip_install(
        "fastapi==0.115.0",
        "uvicorn==0.30.0",
        "transformers",
        "torch",
        "soundfile",
        "numpy",
        "librosa",
    )
)

# ----------------------------- FastAPI setup -----------------------------
web_app = FastAPI(title="Therapeutic ASR API (Swahili + English)")

web_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------- Model Names -----------------------------
EN_MODEL = "cdli/whisper-large-v3_finetuned_kenyan_english_nonstandard_speech_v0.9"
SW_MODEL = "cdli/whisper-small_finetuned_kenyan_swahili_nonstandard_speech_v0.9"

# ----------------------------- Model State -----------------------------
class State:
    en_model = None
    sw_model = None

state = State()

# ----------------------------- Model Loader -----------------------------
def get_model(lang="en"):
    """Load English or Swahili Whisper model."""

    os.environ["TRANSFORMERS_VERBOSITY"] = "error"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
   

    device_idx = 0 if torch.cuda.is_available() else -1

    # English model
    if lang.lower() == "en":
        if state.en_model is None:
            print("🔹 Loading ENGLISH Whisper model...")
            state.en_model = pipeline(
                "automatic-speech-recognition",
                model=EN_MODEL,
                token=os.environ["HF_TOKEN"],
                device=device_idx,
                chunk_length_s=30,
                stride_length_s=(5, 5),
                return_timestamps=True,
                ignore_warning=True,
            )
            print("✅ English model loaded.")
        return state.en_model

    # Kiswahili model
    if lang.lower() == "sw":
        if state.sw_model is None:
            print("🔹 Loading KISWAHILI Whisper model...")
            state.sw_model = pipeline(
                "automatic-speech-recognition",
                model=SW_MODEL,
                token=os.environ["HF_TOKEN"],
                device=device_idx,
                chunk_length_s=30,
                stride_length_s=(5, 5),
                return_timestamps=True,
                ignore_warning=True,
            )
            print("✅ Kiswahili model loaded.")
        return state.sw_model

    raise ValueError("Unsupported language. Use 'en' or 'sw'.")

# ----------------------------- Acoustic Metrics -----------------------------
def compute_acoustic_features(audio_path):
    y, sr = librosa.load(audio_path, sr=16000)
    duration = librosa.get_duration(y=y, sr=sr)

    # Silence/speech segmentation
    intervals = librosa.effects.split(y, top_db=30)
    speech_time = sum((e - s) / sr for s, e in intervals)
    pause_ratio = max(0.0, 1.0 - speech_time / duration)

    # SNR estimation
    if len(intervals) > 0:
        voiced = np.concatenate([y[s:e] for s, e in intervals])
        voiced_rms = np.sqrt(np.mean(voiced ** 2) + 1e-12)

        mask = np.ones_like(y, dtype=bool)
        for s, e in intervals:
            mask[s:e] = False

        noise = y[mask] if np.any(mask) else y
        noise_rms = np.sqrt(np.mean(noise ** 2) + 1e-12)

        snr_db = 20 * np.log10((voiced_rms + 1e-12) / (noise_rms + 1e-12))
    else:
        snr_db = -20.0

    return pause_ratio, snr_db, duration

# ----------------------------- Clarity Scoring -------------------------
def compute_clarity_score(result, speech_rate, pause_ratio, snr_score):
    try:
        # Confidence
        conf = 0.7
        if isinstance(result, dict) and "chunks" in result and result["chunks"]:
            confs = [
                float(c.get("score", c.get("confidence", 0)))
                for c in result["chunks"]
                if isinstance(c, dict)
            ]
            if confs:
                conf = float(np.clip(np.mean(confs), 0, 1))

        rate_score = float(np.clip(speech_rate / 4.0, 0, 1))
        pause_score = float(1 - np.clip(pause_ratio, 0, 1))
        snr_norm = float(np.clip((snr_score + 20) / 50.0, 0, 1))

        clarity = 0.5 * conf + 0.2 * rate_score + 0.2 * pause_score + 0.1 * snr_norm
        return float(np.clip(clarity, 0, 1))

    except Exception as e:
        print("⚠️ clarity score error:", e)
        return 0.7

# ----------------------------- Therapy Recommendation -----------------------------
def generate_recommendations(clarity_score, therapy_goal=None):
    cs = clarity_score * 100
    tips = []

    if cs >= 85:
        tips.append("Excellent clarity! Keep practicing natural pace and breathing.")
    elif cs >= 65:
        tips.append("Good clarity — work on slower articulation and vowel emphasis.")
    elif cs >= 45:
        tips.append("Moderate clarity — practice consistent volume and sound transitions.")
    else:
        tips.append("Low clarity — focus on clear articulation and repetition exercises.")

    if therapy_goal:
        g = therapy_goal.lower()
        if "fluency" in g:
            tips.append("Try slow reading aloud and gentle breathing drills for fluency.")
        elif "clarity" in g:
            tips.append("Practice vowel shaping and rhythm control for clarity.")
        elif "confidence" in g or "projection" in g:
            tips.append("Boost confidence with expressive speaking and posture exercises.")
        elif "pronunciation" in g or "accent" in g:
            tips.append("Improve pronunciation through minimal pairs and imitation.")
        else:
            tips.append(f"Keep working toward your goal: {therapy_goal}. Small daily sessions help.")

    return tips

# ----------------------------- /transcribe -----------------------------
@web_app.post("/transcribe")
async def transcribe(request: Request):
    try:
        lang = request.query_params.get("lang", "en")
        contents = await request.body()

        if not contents:
            return JSONResponse({"error": "Empty audio body"}, status_code=400)

        # Save temporary audio file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        model = get_model(lang)
        print(f"🔹 Transcribing using {lang.upper()} model...")

        result = model(tmp_path)
        transcription = result.get("text", "").strip()

        os.remove(tmp_path)
        gc.collect()

        return JSONResponse({
            "language": lang,
            "transcription": transcription,
            "chunks": result.get("chunks", []),
        })

    except Exception as e:
        print("❌ transcribe error:", e)
        return JSONResponse({"error": str(e)}, status_code=500)

# ----------------------------- /analyze -----------------------------
@web_app.post("/analyze")
async def analyze(request: Request):
    try:
        lang = request.query_params.get("lang", "en")
        therapy_goal = request.query_params.get("goal")

        contents = await request.body()
        if not contents:
            return JSONResponse({"error": "Empty audio body"}, status_code=400)

        # Write temp audio file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        # Acoustic metrics
        pause_ratio, snr_db, duration = compute_acoustic_features(tmp_path)

        # Transcription
        model = get_model(lang)
        print(f"🔹 Analyzing speech using {lang.upper()} model...")

        result = model(tmp_path)
        transcription = result.get("text", "").strip()

        # Speech rate
        words = len(transcription.split())
        speech_rate = words / duration if duration > 0 else 0

        # Final clarity score
        clarity = compute_clarity_score(result, speech_rate, pause_ratio, snr_db)

        # Therapy feedback
        therapy_tips = generate_recommendations(clarity, therapy_goal)

        os.remove(tmp_path)
        gc.collect()

        return JSONResponse({
            "language": lang,
            "transcription": transcription,
            "clarity_score": round(float(clarity), 3),
            "speech_rate_wps": round(float(speech_rate), 2),
            "pause_ratio": round(float(pause_ratio), 3),
            "snr_db": round(float(snr_db), 2),
            "therapy_tips": therapy_tips,
            "therapy_goal": therapy_goal,
        })

    except Exception as e:
        print("❌ analyze error:", e)
        return JSONResponse({"error": str(e)}, status_code=500)

# ----------------------------- Health Check -----------------------------
@web_app.get("/health")
async def health():
    return {"status": "ok"}

# ----------------------------- Modal Serve -----------------------------
@app.function(
    image=image,
    gpu="A10G",
    memory=16384,
    timeout=600,
)
@modal.concurrent(max_inputs=10)
@modal.asgi_app()
def serve_asgi_app():
    get_model("en")
    get_model("sw")
    return web_app
