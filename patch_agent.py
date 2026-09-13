import os
import re

agent_path = "F:/Nqra-lik--main/Nqra-lik--main/agent.py"
with open(agent_path, "r", encoding="utf-8") as f:
    content = f.read()

# Add XTTS imports at the top
import_block = """from ddgs import DDGS
from idarati import fetch_live_context
from tts_preprocessor import prepare_for_tts"""

new_import_block = import_block + """
import torch
import soundfile as sf
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts"""

content = content.replace(import_block, new_import_block)

# Add TTS_BACKEND in env vars
env_vars = """RAG_DISTANCE_THRESHOLD = 12.0"""
new_env_vars = env_vars + """

TTS_BACKEND = os.getenv("TTS_BACKEND", "xtts")
XTTS_MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "xtts_darija")
XTTS_SPEAKER_WAV = os.path.join(XTTS_MODEL_DIR, "speaker_reference.wav")"""
content = content.replace(env_vars, new_env_vars)

# Replace ElevenLabs TTS block and synthesize_speech
tts_pattern = re.compile(r"# ELEVENLABS TTS\n# ============================================================.*?# MAIN ASK FUNCTION", re.DOTALL)

xtts_block = """# LOCAL XTTS TTS & ELEVENLABS FALLBACK
# ============================================================

_xtts_model = None

def load_xtts():
    global _xtts_model
    if _xtts_model is not None:
        return _xtts_model
        
    print("[XTTS] Loading local model...")
    config = XttsConfig()
    config.load_json(os.path.join(XTTS_MODEL_DIR, "config.json"))
    _xtts_model = Xtts.init_from_config(config)
    _xtts_model.load_checkpoint(config, checkpoint_dir=XTTS_MODEL_DIR, vocab_path=os.path.join(XTTS_MODEL_DIR, "vocab.json"), use_deepspeed=False)
    
    if torch.cuda.is_available():
        _xtts_model.cuda()
    
    print("[XTTS] Model loaded successfully.")
    return _xtts_model

def _synthesize_xtts(text: str, out_path: str):
    model = load_xtts()
    print(f"[XTTS] Synthesizing: {text[:50]}...")
    
    # Generate audio
    gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(audio_path=[XTTS_SPEAKER_WAV])
    out = model.inference(
        text,
        "ar",
        gpt_cond_latent,
        speaker_embedding,
        temperature=0.7,
    )
    
    # Save as WAV
    audio_np = torch.tensor(out["wav"]).unsqueeze(0).cpu().numpy()[0]
    sf.write(out_path, audio_np, 24000)

def _fetch_elevenlabs(text_to_speak: str, path: str):
    if not ELEVENLABS_API_KEY or ELEVENLABS_API_KEY == "votre_cle_api_elevenlabs_ici":
        raise RuntimeError("ELEVENLABS_API_KEY manquante.")
        
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}"
    headers = {
        "Accept": "audio/mpeg",
        "Content-Type": "application/json",
        "xi-api-key": ELEVENLABS_API_KEY,
    }
    data = {
        "text": text_to_speak,
        "model_id": "eleven_flash_v2_5",
        "voice_settings": {"stability": 0.5, "similarity_boost": 0.8},
    }
    resp = requests.post(url, json=data, headers=headers, timeout=60)
    resp.raise_for_status()
    with open(path, "wb") as f:
        f.write(resp.content)

# ============================================================
# SYNTHESIZE SPEECH
# ============================================================

async def synthesize_speech(text: str) -> str:
    _ensure_event_loop_policy()
    spoken = clean_reply(text)
    spoken = prepare_for_tts(spoken)
    
    use_xtts = (TTS_BACKEND == "xtts")
    ext = ".wav" if use_xtts else ".mp3"
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as fp:
        temp_audio_path = fp.name

    try:
        if use_xtts:
            await asyncio.to_thread(_synthesize_xtts, spoken, temp_audio_path)
        else:
            await asyncio.to_thread(_fetch_elevenlabs, spoken, temp_audio_path)
        return temp_audio_path
    except Exception as e:
        print(f"[TTS Error] {e}")
        if os.path.exists(temp_audio_path):
            os.remove(temp_audio_path)
        raise

# ============================================================
# MAIN ASK FUNCTION"""

content = tts_pattern.sub(xtts_block, content)

with open(agent_path, "w", encoding="utf-8") as f:
    f.write(content)

print("agent.py modified successfully!")
