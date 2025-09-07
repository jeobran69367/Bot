from typing import List, Tuple
import math
from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL_NAME = 'all-MiniLM-L6-v2'


class Chunker:
    def __init__(self, chunk_size: int = 500, overlap: int = 100):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_text(self, text: str) -> List[str]:
        """Découpe le texte en chunks basés sur tokens approximés (ici caractères).
        Pour de la précision token-wise, utiliser tiktoken ou tokenizer du modèle."""
        words = text.split()
        chunks = []
        i = 0
        while i < len(words):
            chunk_words = words[i:i+self.chunk_size]
            chunks.append(" ".join(chunk_words))
            i += self.chunk_size - self.overlap
        return chunks


class Embedder:
    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: List[str]):
        return self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
