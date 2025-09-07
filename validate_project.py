#!/usr/bin/env python3
"""
Script de validation du projet Agent RAG Automobile
Vérifie que tous les composants fonctionnent correctement.
"""

import os
import sys
import importlib.util
from typing import Dict, List, Any
import requests

def check_python_version() -> bool:
    """Vérifie la version Python."""
    version = sys.version_info
    if version.major >= 3 and version.minor >= 8:
        print(f"✅ Python {version.major}.{version.minor}.{version.micro} - OK")
        return True
    else:
        print(f"❌ Python {version.major}.{version.minor}.{version.micro} - Version 3.8+ requise")
        return False

def check_required_packages() -> bool:
    """Vérifie les packages Python requis."""
    required_packages = [
        'streamlit', 'numpy', 'faiss', 'sentence_transformers', 
        'pdfplumber', 'pytesseract', 'PIL', 'requests'
    ]
    
    missing_packages = []
    for package in required_packages:
        if package == 'PIL':
            package = 'pillow'
        elif package == 'faiss':
            package = 'faiss-cpu'
            
        spec = importlib.util.find_spec(package.replace('-', '_'))
        if spec is None:
            missing_packages.append(package)
        else:
            print(f"✅ {package} - Installé")
    
    if missing_packages:
        print(f"❌ Packages manquants: {', '.join(missing_packages)}")
        print("💡 Installer avec: pip install " + " ".join(missing_packages))
        return False
    
    return True

def check_project_structure() -> bool:
    """Vérifie la structure du projet."""
    required_files = [
        'streamlit_app.py',
        'qa_engine.py',
        'chunks_embeddings.py',
        'vectorstore.py',
        'pdf_utils.py',
        'requirements.txt'
    ]
    
    missing_files = []
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)
        else:
            print(f"✅ {file} - Présent")
    
    if missing_files:
        print(f"❌ Fichiers manquants: {', '.join(missing_files)}")
        return False
    
    return True

def check_ollama_availability() -> Dict[str, Any]:
    """Vérifie la disponibilité d'Ollama."""
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code == 200:
            models = response.json().get('models', [])
            model_names = [model.get('name', 'unknown') for model in models]
            print(f"✅ Ollama disponible avec {len(models)} modèle(s)")
            if models:
                print(f"   Modèles installés: {', '.join(model_names)}")
            return {"available": True, "models": model_names}
        else:
            print(f"⚠️  Ollama répond mais avec erreur (code {response.status_code})")
            return {"available": False, "error": f"HTTP {response.status_code}"}
    except requests.exceptions.ConnectionError:
        print("❌ Ollama non disponible (service non démarré)")
        print("💡 Démarrer avec: ollama serve")
        return {"available": False, "error": "Connection refused"}
    except requests.exceptions.Timeout:
        print("❌ Ollama timeout (service lent)")
        return {"available": False, "error": "Timeout"}
    except Exception as e:
        print(f"❌ Erreur Ollama: {e}")
        return {"available": False, "error": str(e)}

def check_imports() -> bool:
    """Vérifie que tous les modules peuvent être importés."""
    modules = [
        ('chunks_embeddings', ['Embedder', 'Chunker']),
        ('vectorstore', ['FaissStore']),
        ('qa_engine', ['QASystem', 'IntentClassifier', 'OllamaClient']),
        ('pdf_utils', ['extract_text_bytes'])
    ]
    
    success = True
    for module_name, classes in modules:
        try:
            module = importlib.import_module(module_name)
            for class_name in classes:
                if hasattr(module, class_name):
                    print(f"✅ {module_name}.{class_name} - OK")
                else:
                    print(f"❌ {module_name}.{class_name} - Classe manquante")
                    success = False
        except ImportError as e:
            print(f"❌ {module_name} - Erreur d'import: {e}")
            success = False
    
    return success

def test_intent_classification() -> bool:
    """Test rapide du classificateur d'intentions."""
    try:
        from qa_engine import IntentClassifier
        
        classifier = IntentClassifier()
        test_question = "Quel est le prix d'une BMW série 3?"
        result = classifier.classify_intent(test_question)
        
        expected_keys = ['intent', 'confidence', 'entities']
        if all(key in result for key in expected_keys):
            print(f"✅ Classification d'intentions - OK")
            print(f"   Intention: {result['intent']}")
            print(f"   Confiance: {result['confidence']:.2f}")
            return True
        else:
            print(f"❌ Classification d'intentions - Format de résultat incorrect")
            return False
            
    except Exception as e:
        print(f"❌ Classification d'intentions - Erreur: {e}")
        return False

def test_embedding_system() -> bool:
    """Test rapide du système d'embeddings."""
    try:
        from chunks_embeddings import Embedder, Chunker
        
        # Test chunker
        chunker = Chunker(chunk_size=100, overlap=20)
        text = "Ceci est un texte de test pour vérifier le chunking. " * 10
        chunks = chunker.chunk_text(text)
        
        if len(chunks) > 0:
            print(f"✅ Chunker - OK ({len(chunks)} chunks générés)")
        else:
            print("❌ Chunker - Aucun chunk généré")
            return False
        
        # Test embedder
        embedder = Embedder()
        embeddings = embedder.embed_texts(["Test d'embedding"])
        
        if embeddings.shape[0] == 1:
            print(f"✅ Embedder - OK (dimension: {embeddings.shape[1]})")
            return True
        else:
            print("❌ Embedder - Embeddings incorrects")
            return False
            
    except Exception as e:
        print(f"❌ Système d'embeddings - Erreur: {e}")
        return False

def provide_recommendations(results: Dict[str, bool]) -> None:
    """Fournit des recommandations basées sur les résultats des tests."""
    print("\n" + "="*60)
    print("📋 RECOMMANDATIONS")
    print("="*60)
    
    if not results['python_version']:
        print("🔧 Mettre à jour Python vers la version 3.8+")
    
    if not results['packages']:
        print("🔧 Installer les packages manquants avec: pip install -r requirements.txt")
    
    if not results['project_structure']:
        print("🔧 Vérifier que tous les fichiers sont présents dans le répertoire")
    
    if not results['imports']:
        print("🔧 Corriger les erreurs d'import (voir messages d'erreur ci-dessus)")
    
    if not results['ollama']['available']:
        print("🔧 Installer et démarrer Ollama:")
        print("   • Installation: curl -fsSL https://ollama.ai/install.sh | sh")
        print("   • Démarrage: ollama serve")
        print("   • Modèle: ollama pull llama3.2")
    elif len(results['ollama'].get('models', [])) == 0:
        print("🔧 Installer au moins un modèle Ollama:")
        print("   • ollama pull llama3.2")
        print("   • ollama pull mistral")
    
    # Recommandations générales
    print("\n💡 CONSEILS D'UTILISATION:")
    print("• Commencer avec le modèle llama3.2 (léger)")
    print("• Tester d'abord le mode extractif si Ollama pose problème")
    print("• Consulter ethical_analysis.md pour les bonnes pratiques")
    print("• Lire ollama_setup.md pour la configuration détaillée")

def main():
    """Fonction principale de validation."""
    print("🔍 VALIDATION DU PROJET AGENT RAG AUTOMOBILE")
    print("="*60)
    
    results = {}
    
    # Tests de base
    print("\n1. 🐍 VÉRIFICATION PYTHON")
    results['python_version'] = check_python_version()
    
    print("\n2. 📦 VÉRIFICATION PACKAGES")
    results['packages'] = check_required_packages()
    
    print("\n3. 📁 VÉRIFICATION STRUCTURE PROJET")
    results['project_structure'] = check_project_structure()
    
    print("\n4. 📥 VÉRIFICATION IMPORTS")
    results['imports'] = check_imports()
    
    print("\n5. 🤖 VÉRIFICATION OLLAMA")
    results['ollama'] = check_ollama_availability()
    
    # Tests fonctionnels (seulement si les bases sont OK)
    if results['imports']:
        print("\n6. 🧠 TEST CLASSIFICATION INTENTIONS")
        results['intent_classification'] = test_intent_classification()
        
        print("\n7. 🔤 TEST SYSTÈME EMBEDDINGS")
        results['embedding_system'] = test_embedding_system()
    else:
        results['intent_classification'] = False
        results['embedding_system'] = False
    
    # Résumé
    print("\n" + "="*60)
    print("📊 RÉSUMÉ DE LA VALIDATION")
    print("="*60)
    
    total_tests = 0
    passed_tests = 0
    
    for test_name, result in results.items():
        if test_name == 'ollama':
            continue  # Traité séparément
        total_tests += 1
        if result:
            passed_tests += 1
            print(f"✅ {test_name}")
        else:
            print(f"❌ {test_name}")
    
    # Ollama (pas critique)
    if results['ollama']['available']:
        print(f"✅ ollama (bonus)")
    else:
        print(f"⚠️  ollama (optionnel)")
    
    print(f"\nScore: {passed_tests}/{total_tests} tests passés")
    
    if passed_tests == total_tests:
        print("🎉 SYSTÈME PRÊT - Vous pouvez lancer: streamlit run streamlit_app.py")
    elif passed_tests >= total_tests - 2:
        print("⚠️  SYSTÈME PARTIELLEMENT PRÊT - Quelques corrections nécessaires")
    else:
        print("❌ SYSTÈME NON PRÊT - Corrections importantes nécessaires")
    
    # Recommandations
    provide_recommendations(results)

if __name__ == "__main__":
    main()
