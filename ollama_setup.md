# Guide d'installation et configuration Ollama

## Installation d'Ollama

### macOS / Linux
```bash
curl -fsSL https://ollama.ai/install.sh | sh
```

### Windows
Téléchargez et installez depuis : https://ollama.ai/download

## Installation des modèles recommandés

### Modèles légers (recommandés pour débuter)
```bash
# Llama 3.2 (3B paramètres) - Rapide et efficace
ollama pull llama3.2

# Phi-3 Mini (3.8B paramètres) - Optimisé pour les tâches de raisonnement
ollama pull phi3

# Mistral (7B paramètres) - Bon équilibre performance/qualité
ollama pull mistral
```

### Modèles plus puissants (si vous avez les ressources)
```bash
# Llama 3.1 8B - Très performant pour le RAG
ollama pull llama3.1:8b

# CodeLlama - Spécialisé pour le code (utile pour documentation technique)
ollama pull codellama
```

## Démarrage d'Ollama

### Vérifier qu'Ollama fonctionne
```bash
ollama list
```

### Lancer le serveur Ollama (si pas automatique)
```bash
ollama serve
```
Le serveur sera accessible sur `http://localhost:11434`

## Test rapide
```bash
ollama run llama3.2 "Bonjour, peux-tu m'expliquer ce qu'est un moteur diesel ?"
```

## Configuration pour l'application

1. Assurez-vous qu'Ollama fonctionne : `http://localhost:11434`
2. Choisissez votre modèle dans l'interface Streamlit
3. L'application détectera automatiquement si Ollama est disponible

## Modèles recommandés par usage

| Usage | Modèle | Taille | Performance |
|-------|--------|---------|-------------|
| Démonstration | `llama3.2` | 2GB | ⭐⭐⭐ |
| Production légère | `phi3` | 2.3GB | ⭐⭐⭐⭐ |
| Production | `mistral` | 4.1GB | ⭐⭐⭐⭐⭐ |
| Haute performance | `llama3.1:8b` | 4.7GB | ⭐⭐⭐⭐⭐ |

## Troubleshooting

### Ollama ne démarre pas
- Vérifiez que le port 11434 n'est pas utilisé
- Redémarrez le service : `ollama serve`

### Modèle lent
- Utilisez un modèle plus léger (`llama3.2` ou `phi3`)
- Augmentez la RAM disponible
- Fermez les autres applications

### Erreur de connexion
- Vérifiez l'URL : `http://localhost:11434`
- Testez manuellement : `curl http://localhost:11434/api/tags`
