import os
import streamlit as st
import numpy as np
from dotenv import load_dotenv

from chunks_embeddings import Embedder, Chunker
from vectorstore import FaissStore
from qa_engine import QASystem, IntentClassifier
from pdf_utils import extract_text_bytes

# Charger les variables d'environnement
load_dotenv()

# Configuration de la page Streamlit
st.set_page_config(
    page_title="Agent RAG Automobile",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Configuration
INDEX_PATH = "data/faiss_index/index.faiss"
embed_model = "all-MiniLM-L6-v2"

# Sidebar pour configuration et éthique
with st.sidebar:
    st.header("⚙️ Configuration")
    use_ocr = st.checkbox("Activer OCR pour PDFs scannés")
    chunk_size = st.slider("Taille des chunks", 200, 1000, 500)
    overlap = st.slider("Chevauchement", 50, 200, 100)
    
    st.markdown("---")
    st.header("🤖 Modèle LLM")
    llm_choice = st.selectbox(
        "Choisir le modèle LLM",
        ["Ollama (Local)", "Mode Extractif"]
    )
    
    if llm_choice == "Ollama (Local)":
        ollama_model = st.selectbox(
            "Modèle Ollama",
            ["llama3.2", "mistral", "codellama", "phi3"]
        )
        ollama_host = st.text_input("Host Ollama", "http://localhost:11434")
    
    st.markdown("---")
    st.header("⚖️ Enjeux Éthiques")
    if st.button("📋 Voir les considérations éthiques"):
        st.info("""
        **Considérations éthiques importantes :**
        
        🔒 **Confidentialité** : Les données sont traitées localement
        
        🎯 **Biais** : Les réponses peuvent refléter les biais des données d'entraînement
        
        ✅ **Transparence** : Sources des réponses toujours affichées
        
        🛡️ **Fiabilité** : Vérifiez toujours les informations critiques
        
        📊 **Usage responsable** : Ne pas utiliser pour des décisions critiques sans validation
        """)

# Interface principale
st.title("🚗 Agent RAG Automobile")
st.markdown("Système de questions-réponses basé sur vos documents automobiles avec LLM libre (Ollama)")

# Initialisation des composants
chunker = Chunker(chunk_size=chunk_size, overlap=overlap)
embedder = Embedder(model_name=embed_model)

# Charger / créer FAISS store
_example_vec = embedder.model.encode(["cela est un test"], convert_to_numpy=True)
dim = _example_vec.shape[1]
faiss_store = FaissStore(dim=dim, index_path=INDEX_PATH)
faiss_store.load()

# Initialiser le système QA avec le choix LLM
llm_config = {
    "type": llm_choice,
    "model": ollama_model if llm_choice == "Ollama (Local)" else None,
    "host": ollama_host if llm_choice == "Ollama (Local)" else None
}
qa_system = QASystem(embedder=embedder, faiss_store=faiss_store, llm_config=llm_config)

# Section upload et indexation
st.header("📁 Uploader des PDFs de données automobiles")
uploaded_files = st.file_uploader(
    "Choisir un ou plusieurs fichiers PDF", 
    type=["pdf"], 
    accept_multiple_files=True,
    help="Uploadez vos catalogues, fiches techniques, manuels automobiles..."
)

if uploaded_files:
    if st.button("🔍 Indexer les PDFs", type="primary"):
        total_chunks = 0
        vectors_list = []
        metas = []
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for i, uploaded_file in enumerate(uploaded_files):
            status_text.text(f"Traitement de {uploaded_file.name}...")
            
            raw = uploaded_file.read()
            text = extract_text_bytes(raw, use_ocr=use_ocr)
            
            if not text.strip():
                st.warning(f"⚠️ Aucun texte détecté dans {uploaded_file.name}. Essayez l'OCR.")
                continue
                
            chunks = chunker.chunk_text(text)
            emb = embedder.embed_texts(chunks)
            
            # Préparer métadatas
            for c in chunks:
                metas.append({
                    'source': uploaded_file.name,
                    'text': c[:2000]  # tronquer si trop long
                })
            vectors_list.append(emb)
            total_chunks += len(chunks)
            
            # Mise à jour de la barre de progression
            progress_bar.progress((i + 1) / len(uploaded_files))
        
        # Ajouter les vecteurs à FAISS
        if vectors_list:
            all_vectors = np.vstack(vectors_list)
            faiss_store.add(all_vectors, metas)
            st.success(f"✅ Indexation terminée — {total_chunks} chunks ajoutés dans FAISS.")
        else:
            st.info("ℹ️ Aucun nouveau chunk à indexer.")
        
        progress_bar.empty()
        status_text.empty()

st.markdown("---")

# Section analyse d'intentions
st.header("🧠 Analyse d'Intentions")
col1, col2 = st.columns(2)

with col1:
    st.subheader("Types d'intentions détectées")
    intention_examples = {
        "🔍 Recherche technique": "Quelles sont les spécifications du moteur?",
        "💰 Information prix": "Quel est le prix de cette voiture?",
        "🔧 Maintenance": "Comment faire la vidange?",
        "📊 Comparaison": "Compare ces deux modèles",
        "📋 Caractéristiques": "Quelles sont les dimensions?"
    }
    
    for intent, example in intention_examples.items():
        st.markdown(f"**{intent}**")
        st.caption(f"Ex: {example}")

with col2:
    st.subheader("Entités reconnues")
    entity_examples = {
        "🚗 Modèle": "BMW X5, Audi A4",
        "🏭 Marque": "Mercedes, Toyota", 
        "🔧 Pièce": "Moteur, freins, transmission",
        "📅 Année": "2023, 2024",
        "💰 Prix": "€, dollars, prix"
    }
    
    for entity, example in entity_examples.items():
        st.markdown(f"**{entity}**")
        st.caption(f"Ex: {example}")

# Section Q&A principale
st.header("💬 Poser une question")

question = st.text_input(
    "Votre question sur les véhicules",
    placeholder="Ex: Quelles sont les caractéristiques techniques de la BMW série 3?"
)

col1, col2 = st.columns(2)
with col1:
    top_k = st.slider("Nombre de passages récupérés", 1, 10, 5)
with col2:
    confidence_threshold = st.slider("Seuil de confiance", 0.0, 1.0, 0.7)

if st.button("🎯 Poser la question", type="primary") and question.strip():
    
    # Analyse d'intention
    with st.spinner("🧠 Analyse de l'intention..."):
        intent_classifier = IntentClassifier()
        intent_result = intent_classifier.classify_intent(question)
        
    st.subheader("🎯 Analyse de l'intention")
    intent_col1, intent_col2 = st.columns(2)
    
    with intent_col1:
        st.metric("Intention détectée", intent_result["intent"])
        st.metric("Confiance", f"{intent_result['confidence']:.2f}")
    
    with intent_col2:
        if intent_result["entities"]:
            st.write("**Entités détectées:**")
            for entity in intent_result["entities"]:
                st.badge(entity)
        else:
            st.write("Aucune entité spécifique détectée")
    
    # Recherche dans la base de connaissances
    with st.spinner("🔍 Recherche des passages pertinents..."):
        results = qa_system.retrieve(question, top_k=top_k)
    
    if not results:
        st.info("ℹ️ Aucun passage trouvé dans l'index. Indexez des PDFs d'abord.")
    else:
        # Afficher les passages retrouvés
        st.subheader("📄 Passages retrouvés")
        
        for i, (meta, dist) in enumerate(results):
            confidence = max(0, 1 - dist)  # Convertir distance en confiance
            
            if confidence >= confidence_threshold:
                with st.expander(f"📄 Source: {meta.get('source')} (Confiance: {confidence:.2f})", expanded=i<2):
                    st.write(meta.get('text', ''))
                    st.caption(f"Distance: {dist:.4f}")
        
        st.markdown("---")
        
        # Génération de la réponse synthétique
        st.subheader("🤖 Réponse synthétique")
        
        with st.spinner("🤖 Génération de la réponse..."):
            answer = qa_system.generate_answer(question, results, intent_result)
        
        st.write(answer)
        
        # Informations sur la génération
        st.caption(f"🔧 Modèle utilisé: {llm_choice}")
        if llm_choice == "Ollama (Local)":
            st.caption(f"🏠 Modèle local: {ollama_model}")

# Section informations sur le système
st.markdown("---")
st.header("📊 Informations du système")

col1, col2, col3 = st.columns(3)

with col1:
    if faiss_store.index.ntotal > 0:
        st.metric("📚 Documents indexés", faiss_store.index.ntotal)
    else:
        st.metric("📚 Documents indexés", 0)

with col2:
    st.metric("🤖 Modèle d'embedding", embed_model)

with col3:
    st.metric("🧠 Système LLM", llm_choice)

# Footer avec considérations éthiques
st.markdown("---")
st.markdown("""
### ⚖️ Considérations éthiques et limitations

**🔒 Confidentialité**: Toutes les données sont traitées localement, aucune donnée n'est envoyée vers des serveurs externes.

**🎯 Biais et fiabilité**: Les réponses peuvent refléter les biais présents dans les documents source. Vérifiez toujours les informations critiques.

**📊 Transparence**: Les sources de chaque réponse sont toujours affichées pour permettre la vérification.

**🛡️ Usage responsable**: Ce système est destiné à l'aide à la décision, pas à la prise de décision automatique pour des aspects critiques de sécurité.

---
*Développé pour démonstration académique. Pour la production: sécurisez les entrées, limitez la taille des documents, ajoutez l'authentification.*
""")