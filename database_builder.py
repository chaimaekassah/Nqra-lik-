import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

DATA_DIR = "data"
VECTOR_DB_DIR = "vector_db"

def build_database():
    print(f"Chargement des documents depuis '{DATA_DIR}'...")
    if not os.path.exists(DATA_DIR):
        print(f"❌ Erreur: Dossier {DATA_DIR} introuvable.")
        return
        
    loader = DirectoryLoader(DATA_DIR, glob="**/*.txt", loader_cls=TextLoader, loader_kwargs={'encoding': 'utf-8'})
    documents = loader.load()
    
    if not documents:
        print("⚠️ Aucun document .txt trouvé.")
        return
        
    print(f"✔️ {len(documents)} fichiers chargés.")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    texts = text_splitter.split_documents(documents)
    
    print("Chargement du modèle multilingue...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    
    print(f"Création de la base vectorielle dans '{VECTOR_DB_DIR}'...")
    if os.path.exists(VECTOR_DB_DIR):
        import shutil
        shutil.rmtree(VECTOR_DB_DIR)
        
    vectorstore = Chroma.from_documents(
        documents=texts, 
        embedding=embeddings, 
        persist_directory=VECTOR_DB_DIR
    )
    vectorstore.persist()
    print("✅ Base de données reconstruite avec succès !")

if __name__ == "__main__":
    build_database()
