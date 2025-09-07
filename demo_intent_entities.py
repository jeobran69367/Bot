#!/usr/bin/env python3
"""
Script de démonstration des capacités d'analyse d'intentions et d'entités
du système RAG Automobile.

Usage: python demo_intent_entities.py
"""

import sys
import os
sys.path.append(os.path.dirname(__file__))

from qa_engine import IntentClassifier

def demo_intent_classification():
    """Démontre la classification d'intentions."""
    
    print("🧠 DÉMONSTRATION - Analyse d'Intentions et Entités")
    print("=" * 60)
    
    classifier = IntentClassifier()
    
    # Questions de test couvrant différents cas d'usage
    test_questions = [
        "Quelles sont les spécifications techniques du moteur de la BMW série 3 2024?",
        "Combien coûte une Audi A4 neuve en 2024?",
        "Comment faire la vidange d'une Mercedes Classe A?",
        "Compare la Toyota Corolla et la Honda Civic",
        "Quelles sont les dimensions du coffre de la Peugeot 308?",
        "Je cherche des informations sur les freins ABS",
        "Quel est le meilleur SUV électrique en 2024?",
        "Pneus hiver recommandés pour Golf 2023",
        "Prix révision BMW X5 chez le concessionnaire",
        "Différence entre moteur essence et diesel"
    ]
    
    print("\n📋 ANALYSE DES QUESTIONS DE TEST")
    print("-" * 40)
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n{i}. Question: \"{question}\"")
        
        result = classifier.classify_intent(question)
        
        # Affichage formaté des résultats
        print(f"   🎯 Intention: {result['intent'].replace('_', ' ').title()}")
        print(f"   📊 Confiance: {result['confidence']:.2f}")
        
        if result['entities']:
            print(f"   🏷️  Entités: {', '.join(result['entities'])}")
        else:
            print(f"   🏷️  Entités: Aucune entité spécifique détectée")
        
        print("   " + "-" * 35)


def demo_entity_extraction():
    """Démontre l'extraction d'entités spécifique."""
    
    print("\n\n🏷️ DÉMONSTRATION - Extraction d'Entités Détaillée")
    print("=" * 60)
    
    classifier = IntentClassifier()
    
    # Textes riches en entités
    entity_rich_texts = [
        "La BMW série 3 2024 coûte environ 45000€ avec un moteur de 280 chevaux",
        "Pour la révision de votre Mercedes 2022, changez les freins tous les 60000 km",
        "Comparaison Audi A4 vs BMW série 3: l'Audi consomme 6.5L/100km",
        "Le coffre de la Peugeot 308 fait 420 litres avec la banquette rabattue",
        "Les pneus Michelin sont recommandés pour la Toyota Corolla 2023"
    ]
    
    for i, text in enumerate(entity_rich_texts, 1):
        print(f"\n{i}. Texte: \"{text}\"")
        
        result = classifier.classify_intent(text)
        
        print(f"   📊 Analyse:")
        print(f"   • Intent: {result['intent']}")
        print(f"   • Confiance: {result['confidence']:.2f}")
        
        if result['entities']:
            print(f"   • Entités extraites:")
            for entity in result['entities']:
                print(f"     - {entity}")
        else:
            print(f"   • Aucune entité extraite")


def demo_intent_patterns():
    """Démontre les patterns d'intentions."""
    
    print("\n\n📋 PATTERNS D'INTENTIONS CONFIGURÉS")
    print("=" * 60)
    
    classifier = IntentClassifier()
    
    print("\nMotifs par intention:")
    for intent, keywords in classifier.intent_patterns.items():
        print(f"\n🎯 {intent.replace('_', ' ').title()}:")
        print(f"   Mots-clés: {', '.join(keywords)}")
    
    print("\n\nMotifs d'entités:")
    for entity_type, patterns in classifier.entity_patterns.items():
        print(f"\n🏷️  {entity_type.title()}:")
        if isinstance(patterns, list):
            print(f"   Valeurs: {', '.join(patterns[:5])}{'...' if len(patterns) > 5 else ''}")
        else:
            print(f"   Pattern regex: {patterns}")


def interactive_demo():
    """Mode interactif pour tester ses propres questions."""
    
    print("\n\n🎮 MODE INTERACTIF")
    print("=" * 60)
    print("Tapez vos questions pour tester l'analyse d'intentions!")
    print("(Tapez 'quit' pour quitter)\n")
    
    classifier = IntentClassifier()
    
    while True:
        try:
            question = input("❓ Votre question: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("👋 Au revoir!")
                break
            
            if not question:
                continue
            
            result = classifier.classify_intent(question)
            
            print(f"\n📊 Résultat:")
            print(f"   🎯 Intention: {result['intent'].replace('_', ' ').title()}")
            print(f"   📊 Confiance: {result['confidence']:.2f}")
            
            if result['entities']:
                print(f"   🏷️  Entités: {', '.join(result['entities'])}")
            else:
                print(f"   🏷️  Entités: Aucune détectée")
            
            print("-" * 40)
            
        except KeyboardInterrupt:
            print("\n👋 Au revoir!")
            break
        except Exception as e:
            print(f"❌ Erreur: {e}")


if __name__ == "__main__":
    # Exécution des démonstrations
    demo_intent_classification()
    demo_entity_extraction()
    demo_intent_patterns()
    
    # Demander si l'utilisateur veut le mode interactif
    try:
        choice = input("\n🎮 Voulez-vous essayer le mode interactif? (o/N): ").strip().lower()
        if choice in ['o', 'oui', 'y', 'yes']:
            interactive_demo()
    except KeyboardInterrupt:
        print("\n👋 Au revoir!")
