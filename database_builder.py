import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

DATA_DIR = "data"
VECTOR_DB_DIR = "vector_db"

def build_database():
    print(f"Chargement des documents depuis le dossier '{DATA_DIR}'...")
    
    if not os.path.exists(DATA_DIR) or not os.listdir(DATA_DIR):
        print(f"❌ Le dossier '{DATA_DIR}' est vide ou n'existe pas. Veuillez exécuter scraper.py en premier.")
        return
        
    # Charger tous les fichiers .txt
    loader = DirectoryLoader(DATA_DIR, glob="**/*.txt", loader_cls=TextLoader, loader_kwargs={'encoding': 'utf-8'})
    documents = loader.load()
    
    if not documents:
        print(f"⚠️ Aucun document n'a été chargé.")
        return
        
    print(f"✔️ {len(documents)} document(s) chargé(s).")
    print("Découpage des documents en sous-parties...")
    
    # Découpage du texte court et sans perdre de contexte
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )
    texts = text_splitter.split_documents(documents)
    print(f"✔️ {len(texts)} fragments (chunks) créés.")
    
    print("Chargement du modèle d'embeddings (sentence-transformers/all-MiniLM-L6-v2)...")
    # Ce modèle convertira nos textes en vecteurs
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    print(f"Création de la base vectorielle ChromaDB dans '{VECTOR_DB_DIR}'...")
    # Sauvegarde des embeddings et du texte original dans Chroma
    vectorstore = Chroma.from_documents(
        documents=texts, 
        embedding=embeddings, 
        persist_directory=VECTOR_DB_DIR
    )
    
    # Sur les anciennes versions on appliquait persist(), avec les versions récentes Chroma le fait auto
    # Parfois necessaire de forcer
    vectorstore.persist()
    print("✅ Indexation réussie ! Base de données prête pour l'Agent.")

if __name__ == "__main__":
    print("Démarrage du bâtisseur de base de connaissances (RAG)...")
    build_database()
