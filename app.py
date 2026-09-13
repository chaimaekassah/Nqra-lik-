import asyncio
import os
import tempfile

from playsound import playsound
from scipy.io.wavfile import write
import numpy as np
import sounddevice as sd

try:
    import arabic_reshaper
    from bidi.algorithm import get_display
except Exception:
    arabic_reshaper = None

    def get_display(text):
        return text

from agent import ask, synthesize_speech, transcribe_audio, get_vectorstore, _ensure_event_loop_policy


def display_arabic(text: str) -> str:
    if arabic_reshaper is None:
        return text
    try:
        return get_display(arabic_reshaper.reshape(text))
    except Exception:
        return text


def speech_to_text():
    fs, seconds = 44100, 5
    print("\n🎙️ Écoute en cours (5s)... Dites votre demande en Darija.")
    myrecording = sd.rec(int(seconds * fs), samplerate=fs, channels=1, dtype=np.int16)
    sd.wait()

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as fp:
        temp_audio_path = fp.name
        write(temp_audio_path, fs, myrecording)

    try:
        transcription = transcribe_audio(temp_audio_path)
        print(f"✔️ Vous avez dit : {transcription}")
        return transcription
    except Exception as e:
        print(f"❌ Erreur transcription : {e}")
        return None
    finally:
        if os.path.exists(temp_audio_path):
            os.remove(temp_audio_path)


def main():
    print("=" * 60)
    print("🤖 Agent Nqra lik (نقرأ ليك) - Version RAG Locale")
    print("=" * 60)
    print("⏳ Chargement de la mémoire locale (ChromaDB)...")
    get_vectorstore()
    print("✔️ Prêt.")

    while True:
        try:
            input("\n👉 Appuyez sur [Entrée] pour parler ou [Ctrl+C] pour quitter...")
        except (KeyboardInterrupt, EOFError):
            print("\nBslama!")
            break

        user_query = speech_to_text()
        if not user_query:
            continue

        print("🔍 Recherche dans la base de données locale...")
        try:
            result = ask(user_query)
            if result["source"] == "local":
                print(f"✔️ Trouvé localement (Score: {result['score']:.2f})")
            elif result["source"] == "web":
                print("🌐 Recherche Web...")
            print("-" * 60)
            print(display_arabic(result["reply"]))
            print("-" * 60)
            audio_path = asyncio.run(synthesize_speech(result["reply"]))
            try:
                playsound(audio_path)
            finally:
                if os.path.exists(audio_path):
                    os.remove(audio_path)
        except Exception as e:
            print(f"❌ Erreur : {e}")


if __name__ == "__main__":
    _ensure_event_loop_policy()
    main()
