import os
import re
from typing import List, Dict, Any
import numpy as np
import requests
import json

from chunks_embeddings import Embedder
from vectorstore import FaissStore


class IntentClassifier:
    """Classe pour classifier les intentions et extraire les entités des questions."""
    
    def __init__(self):
        # Dictionnaire des intentions avec mots-clés
        self.intent_patterns = {
            "recherche_technique": ["spécifications", "caractéristiques", "technique", "moteur", "performance", "puissance", "couple"],
            "information_prix": ["prix", "coût", "tarif", "combien", "€", "euro", "dollar"],
            "maintenance": ["entretien", "vidange", "révision", "maintenance", "réparation", "service"],
            "comparaison": ["compare", "différence", "vs", "versus", "meilleur", "choix"],
            "caracteristiques": ["dimensions", "taille", "poids", "couleur", "options", "équipement"]
        }
        
        # Patterns pour extraire les entités
        self.entity_patterns = {
            "marque": ["bmw", "mercedes", "audi", "volkswagen", "toyota", "honda", "ford", "peugeot", "renault", "citroën"],
            "modele": ["série 3", "classe a", "golf", "corolla", "civic", "focus", "308", "megane", "c3"],
            "annee": r"\b(19|20)\d{2}\b",
            "prix": r"€|euros?|dollars?|\$",
            "piece": ["moteur", "freins", "transmission", "pneus", "batterie", "climatisation"]
        }
    
    def classify_intent(self, question: str) -> Dict[str, Any]:
        """Classifie l'intention de la question et extrait les entités."""
        question_lower = question.lower()
        
        # Classification d'intention
        intent_scores = {}
        for intent, keywords in self.intent_patterns.items():
            score = sum(1 for keyword in keywords if keyword in question_lower)
            if score > 0:
                intent_scores[intent] = score / len(keywords)
        
        # Intention avec le score le plus élevé
        if intent_scores:
            best_intent = max(intent_scores, key=intent_scores.get)
            confidence = intent_scores[best_intent]
        else:
            best_intent = "generale"
            confidence = 0.5
        
        # Extraction des entités
        entities = []
        for entity_type, patterns in self.entity_patterns.items():
            if isinstance(patterns, list):
                for pattern in patterns:
                    if pattern in question_lower:
                        entities.append(f"{entity_type}: {pattern}")
            else:  # regex pattern
                matches = re.findall(patterns, question, re.IGNORECASE)
                for match in matches:
                    entities.append(f"{entity_type}: {match}")
        
        return {
            "intent": best_intent,
            "confidence": confidence,
            "entities": entities
        }


class OllamaClient:
    """Client pour interagir avec Ollama."""
    
    def __init__(self, host: str = "http://localhost:11434", model: str = "llama3.2"):
        self.host = host.rstrip('/')
        self.model = model
    
    def is_available(self) -> bool:
        """Vérifie si Ollama est disponible."""
        try:
            response = requests.get(f"{self.host}/api/tags", timeout=5)
            return response.status_code == 200
        except:
            return False
    
    def generate(self, prompt: str) -> str:
        """Génère une réponse avec Ollama."""
        try:
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "top_p": 0.9,
                    "max_tokens": 512
                }
            }
            
            response = requests.post(
                f"{self.host}/api/generate",
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                return response.json().get("response", "Erreur dans la génération")
            else:
                return f"Erreur Ollama: {response.status_code}"
                
        except Exception as e:
            return f"Erreur connexion Ollama: {str(e)}"


class QASystem:
    def __init__(self, embedder: Embedder, faiss_store: FaissStore, llm_config: Dict[str, Any] = None):
        self.embedder = embedder
        self.faiss_store = faiss_store
        self.llm_config = llm_config or {"type": "Mode Extractif"}
        
        # Initialiser le client Ollama si nécessaire
        if self.llm_config.get("type") == "Ollama (Local)":
            self.ollama_client = OllamaClient(
                host=self.llm_config.get("host", "http://localhost:11434"),
                model=self.llm_config.get("model", "llama3.2")
            )
        else:
            self.ollama_client = None

    def retrieve(self, question: str, top_k: int = 5):
        """Recherche les passages les plus pertinents."""
        q_vec = self.embedder.model.encode([question], convert_to_numpy=True)
        results = self.faiss_store.search(q_vec, top_k=top_k)
        return results

    def generate_answer(self, question: str, retrieved: List, intent_result: Dict[str, Any] = None) -> str:
        """Génère une réponse basée sur les passages récupérés."""
        if not retrieved:
            return "❌ Aucune information trouvée dans les documents indexés."

        # Préparer les passages
        passages = []
        for meta, dist in retrieved:
            source = meta.get('source', 'source inconnue')
            text = meta.get('text', '')
            passages.append(f"📄 **{source}**:\n{text}\n")

        combined_passages = "\n".join(passages)

        # Mode Ollama
        if self.llm_config.get("type") == "Ollama (Local)" and self.ollama_client:
            if not self.ollama_client.is_available():
                return f"❌ **Ollama non disponible**\n\nPassages pertinents trouvés :\n\n{combined_passages}"
            
            # Construction du prompt avec contexte d'intention
            intent_context = ""
            if intent_result:
                intent_context = f"""
**Intention détectée**: {intent_result.get('intent', 'générale')}
**Entités**: {', '.join(intent_result.get('entities', []))}

"""

            prompt = f"""Tu es un assistant expert en automobiles. Réponds précisément à la question en utilisant UNIQUEMENT les passages fournis ci-dessous. Si l'information n'est pas dans les passages, dis clairement "Information non trouvée dans les documents".

{intent_context}
**PASSAGES SOURCES**:
{combined_passages}

**QUESTION**: {question}

**INSTRUCTIONS**:
- Utilise uniquement les informations des passages fournis
- Cite les sources quand tu donnes une information
- Si tu ne trouves pas la réponse, dis-le clairement
- Sois précis et technique quand c'est approprié
- Structure ta réponse de manière claire

**RÉPONSE**:"""

            return self.ollama_client.generate(prompt)
        
        # Mode extractif par défaut
        return f"""**🔍 Mode Extractif** - Passages les plus pertinents :

{combined_passages}

💡 **Conseil**: Activez Ollama pour une réponse synthétique automatique."""