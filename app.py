import os
import time
import tempfile
import asyncio
import warnings

warnings.filterwarnings("ignore", message=".*has been renamed to.*")

import edge_tts
from playsound import playsound
from dotenv import load_dotenv

import arabic_reshaper
from bidi.algorithm import get_display

import sounddevice as sd
from scipy.io.wavfile import write
import numpy as np

from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from groq import Groq
from duckduckgo_search import DDGS

# Charger les variables d'environnement depuis le fichier .env
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    print("❌ Erreur : Veuillez définir GROQ_API_KEY dans un fichier .env")
    print("💡 Astuce : Vous pouvez copier le fichier .env.example pour créer votre .env")
    exit(1)

# Initialisation du client Groq brut pour l'audio (Whisper)
try:
    groq_client = Groq(api_key=GROQ_API_KEY)
except Exception as e:
    print(f"❌ Erreur d'initialisation de Groq Config : {e}")
    exit(1)

# Configuration de Groq pour Llama 3.3 via Langchain
try:
    llm = ChatGroq(
        # Llama 3.3 70B
        model_name="llama-3.3-70b-versatile",
        temperature=0.3,
        groq_api_key=GROQ_API_KEY
    )
except Exception as e:
    print(f"❌ Erreur d'initialisation de Groq LLM : {e}")
    exit(1)

# Configuration de la base de données RAG
VECTOR_DB_DIR = "vector_db"
print("⏳ Chargement du modèle d'embeddings et de la Mémoire ChromaDB...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2", model_kwargs={'device': 'cpu'})

try:
    vectorstore = Chroma(persist_directory=VECTOR_DB_DIR, embedding_function=embeddings)
    # Retriever : extraire les 2 documents les plus pertinents
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
except Exception as e:
    print(f"❌ Erreur ChromaDB : {e}. Avez-vous exécuté 'scraper.py' puis 'database_builder.py' ?")
    exit(1)

async def text_to_speech_darija(text):
    """
    Convertit le texte de l'IA en son avec Edge TTS et le lit.
    Edge TTS utilise les voix Microsoft gratuites. 
    Pour l'Arabe/Darija on prend une voix qui résonne bien : ar-MA ou ar-SA selon ce qui est installé.
    """
    try:
        # ar-MA-MounaNeural est la voix marocaine féminine officielle Microsoft (très naturelle pour la Darija)
        voice = "ar-MA-MounaNeural" 
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
            temp_audio_path = fp.name
            
        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(temp_audio_path)
        
        # Jouer le son avec playsound
        playsound(temp_audio_path)
        
        os.remove(temp_audio_path)
    except Exception as e:
        print(f"❌ Erreur Audio (TTS) : {e}")

def speech_to_text():
    """
    Écoute l'utilisateur au micro (enregistrement direct 5 secondes) et demande à Groq Whisper de retranscrire.
    """
    fs = 44100  # Fréquence d'échantillonnage
    seconds = 5  # Durée de l'enregistrement
    
    print(f"\n🎙️ À vous de parler ! Enregistrement de {seconds} secondes (Dites: 'Bghit nsaweb la carte')...")
    
    # Enregistrer le son
    myrecording = sd.rec(int(seconds * fs), samplerate=fs, channels=1, dtype=np.int16)
    sd.wait()  # Attendre la fin de l'enregistrement
    print("✅ Fin de l'enregistrement.")
    
    print("⏳ Transcription en cours (Groq Whisper)...")
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as fp:
        temp_audio_path = fp.name
        write(temp_audio_path, fs, myrecording)
            
    try:
        # Utiliser l'API Groq Whisper pour la transcription
        with open(temp_audio_path, "rb") as file:
            transcription_response = groq_client.audio.transcriptions.create(
                file=(temp_audio_path, file.read()),
                model="whisper-large-v3-turbo",
                language="ar", # L'arabe permet de capter la darija
                # Le prompt DOIT être dans la même langue/alphabet attendus pour guider Whisper
                prompt="هذا تسجيل بالدارجة المغربية. بغيت نصاوب لاكارت، وشنو خاصني نجيب ل إسقاط من الحالة المدنية."
            )
        
        transcription = transcription_response.text.strip()
        print(f"✔️ Vous avez dit : {transcription}")
        
        os.remove(temp_audio_path)
        return transcription
    except Exception as e:
        print(f"❌ Erreur lors de la transcription : {e}")
        try:
            os.remove(temp_audio_path)
        except:
            pass
        return None

def main():
    print("="*60)
    print("🤖 Agent Nqra lik (نقرأ ليك) - L'Assistant Administratif Augmenté")
    print("="*60)
    print("Liaisons réussies : Groq (Llama 3.3) | Google (Gemini 1.5) | RAG Local\n")
    
    while True:
        try:
            input("👉 Appuyez sur [Entrée] pour parler ou [Ctrl+C] pour quitter l'assistant...")
        except KeyboardInterrupt:
            print("\nÀ bientôt ! bslama !")
            break
            
        user_query = speech_to_text()
        
        if not user_query:
            continue
            
        print("🔍 Interrogation des textes officiels de l'administration (RAG)...")
        # Obtenir les documents avec leur score de pertinence (distance L2)
        docs_and_scores = vectorstore.similarity_search_with_score(user_query, k=2)
        
        context = ""
        is_relevant = False
        if docs_and_scores:
            best_score = docs_and_scores[0][1]
            if best_score < 1.3:
                is_relevant = True
                context = "\n".join([doc.page_content for doc, _ in docs_and_scores])
                print(f"✔️ Document pertinent trouvé localement (Score: {best_score:.2f})")
                
        if not is_relevant:
            print("🌐 Information non trouvée localement. Recherche Web en cours (Idarati/Maroc)...")
            try:
                web_results = []
                with DDGS() as ddgs:
                    # On lance une recherche ciblée sur le Maroc
                    keywords = user_query + " maroc OR site:idarati.ma"
                    for r in ddgs.text(keywords, region="ma-fr", max_results=3):
                        web_results.append(r['body'])
                if web_results:
                    context = "Informations trouvées sur Internet:\n" + "\n".join(web_results)
                    print("✔️ Données récupérées depuis le web.")
                else:
                    context = "Aucune procédure exacte trouvée, ni dans la base ni sur internet."
            except Exception as e:
                print(f"❌ Erreur lors de la recherche web : {e}")
                context = "Aucune procédure exacte trouvée dans la base."
            
        print("🧠 Analyse de la procédure par l'IA (Llama 3.3)...")
        
        prompt_agent = f"""Tu es "Nqra lik", un assistant virtuel marocain très chaleureux.
Ton objectif est de répondre à la question du citoyen en te basant **exclusivement** sur le contexte fourni ci-dessous.

CRITÈRES STRICTS (TRÈS IMPORTANT) :
1. **LANGUE** : Tu DOIS répondre exclusivement en **Darija marocaine authentique**. AUCUN mot d'arabe classique ("فصحى").
2. **ALPHABET** : Écris UNIQUEMENT en **caractères arabes (الحروف العربية)** pour que la voix lise avec le bon accent.
3. **PERTINENCE** : Réponds UNIQUEMENT à la procédure exacte que l'utilisateur demande. S'il demande la "carte", ne parle PAS du "passeport" même si c'est dans le texte, et vice versa.
4. **TRADUCTION DARIJA PUR** :
   - Dis "يلا بغيتي" (Ila bghiti) au lieu de "إذا كنتي بغيتي" ou "إذا أردت".
   - Dis "خاصك" au lieu de "يجب عليك".
   - Dis "ديال" ou "نتاع" au lieu de mots classiques.
   - Dis "فوتوكوبي" ou "نسخة" au lieu de "نسخة مطابقة للأصل".
   - Dis "تصاور" au lieu de "فوتوغرافيات".
   - Dis "تنبر" au lieu de "طابع".
   - Dis "باش" au lieu de "من أجل" ou "لكي".
   - Ne dis jamais "أتمنى أن أكون ساعدتك", dis plutôt "نتمنى نكون فدتك أ سيدي" ou "مرحبا".
5. Parle à la personne avec respect (ex: "أسيدي", "أيا الحاج", "خويا", "الواليد") et sois direct.

Contexte Officiel Récupéré :
{context}

Demande du citoyen : "{user_query}"

Ta réponse (très claire, en pure Darija marocaine alphabet arabe, sans introduction formelle) :
"""
        try:
            # Demander la réponse
            response = llm.invoke(prompt_agent)
            agent_reply = response.content
            
            reshaped_text = arabic_reshaper.reshape(agent_reply)
            bidi_text = get_display(reshaped_text)
            
            print("\n" + "="*60)
            print("📝 Trace Écrite (Pour accompagnateur ou révision locale) :")
            print(bidi_text)
            print("="*60 + "\n")
            
            print("🔊 Génération du son et lecture (Edge TTS)...")
            asyncio.run(text_to_speech_darija(agent_reply))
            
        except Exception as e:
            print(f"❌ Erreur avec l'API Groq : {e}")

if __name__ == "__main__":
    # Correction pour asyncio sur Windows (évite certaines erreurs lié à de fermeture de connexion)
    if os.name == 'nt':
        import sys
        if sys.version_info >= (3, 8):
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
            
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 بسلامة! À bientôt avec Nqra lik.")
        try:
            exit(0)
        except SystemExit:
            os._exit(0)
    except Exception as e:
        print(f"\n❌ Une erreur inattendue est survenue : {e}")
        try:
            exit(1)
        except SystemExit:
            os._exit(1)
