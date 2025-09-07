import os
import numpy as np
import faiss
from typing import List, Tuple


class FaissStore:
    def __init__(self, dim: int, index_path: str = "data/faiss_index/index.faiss"):
        self.dim = dim
        self.index_path = index_path
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        self.index = faiss.IndexFlatL2(dim)
        self.metadatas = [] # list of dicts with metadata per vector

    def add(self, vectors: np.ndarray, metadatas: List[dict]):
        assert vectors.shape[1] == self.dim
        self.index.add(vectors)
        self.metadatas.extend(metadatas)
        self.save()

    def save(self):
        faiss.write_index(self.index, self.index_path)
        # Save metadatas
        meta_path = self.index_path + ".meta.npy"
        np.save(meta_path, np.array(self.metadatas, dtype=object), allow_pickle=True)

    def load(self):
        if os.path.exists(self.index_path):
            self.index = faiss.read_index(self.index_path)
            meta_path = self.index_path + ".meta.npy"
            if os.path.exists(meta_path):
                self.metadatas = list(np.load(meta_path, allow_pickle=True))
            else:
                self.metadatas = []
            return True
        return False

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> List[Tuple[dict, float]]:
        D, I = self.index.search(query_vector, top_k)
        results = []
        for dist, idx in zip(D[0], I[0]):
            if idx < len(self.metadatas):
                results.append((self.metadatas[idx], float(dist)))
        return results