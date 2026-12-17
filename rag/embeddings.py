"""
Embedding Generation Module for RAG.

This module handles generating embeddings for text chunks using
sentence-transformers. All embeddings are generated from grounded
graph facts - no generic medical knowledge.
"""

import logging
import sys
import os
from typing import List, Optional
from pathlib import Path
import numpy as np

# Ensure project root is on sys.path for direct execution
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    SentenceTransformer = None

from rag.chunking import TextChunk

logger = logging.getLogger(__name__)


class EmbeddingModel:
    """
    Wrapper around sentence-transformers for generating embeddings.
    
    This class provides a clean interface for embedding generation,
    with lazy loading of the model and caching.
    
    Attributes:
        model_name: Name of the sentence-transformer model to use.
        model: The loaded SentenceTransformer model (lazy-loaded).
        embedding_dim: Dimension of the embeddings (depends on model).
    """
    
    # Default model: all-MiniLM-L6-v2 is fast and good for semantic search
    DEFAULT_MODEL = "all-MiniLM-L6-v2"
    
    def __init__(self, model_name: Optional[str] = None):
        """
        Initialize the embedding model.
        
        Args:
            model_name: Name of the sentence-transformer model.
                       Defaults to "all-MiniLM-L6-v2" (fast, 384-dim).
                       Other options: "all-mpnet-base-v2" (slower, 768-dim, better quality).
        """
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "sentence-transformers not installed. "
                "Install with: pip install sentence-transformers"
            )
        
        self.model_name = model_name or self.DEFAULT_MODEL
        self._model: Optional[SentenceTransformer] = None
        self._embedding_dim: Optional[int] = None
        
        logger.info(f"Initialized EmbeddingModel with model: {self.model_name}")
    
    @property
    def model(self) -> SentenceTransformer:
        """Lazy-load the model on first access."""
        if self._model is None:
            logger.info(f"Loading sentence-transformer model: {self.model_name}")
            
            # Determine device: MPS (Mac) > CUDA (NVIDIA) > CPU
            device = "cpu"
            try:
                import torch
                if torch.backends.mps.is_available():
                    device = "mps"
                    logger.info("🔥 MPS (Mac M-series) acceleration enabled!")
                elif torch.cuda.is_available():
                    device = "cuda"
                    logger.info("🔥 CUDA acceleration enabled!")
            except ImportError:
                pass
            
            self._model = SentenceTransformer(self.model_name, device=device)
            # Get embedding dimension from model
            test_embedding = self._model.encode("test", convert_to_numpy=True)
            self._embedding_dim = test_embedding.shape[0]
            logger.info(f"Model loaded. Embedding dimension: {self._embedding_dim}")
        
        return self._model
    
    @property
    def embedding_dim(self) -> int:
        """Get the embedding dimension."""
        if self._embedding_dim is None:
            # Trigger model loading
            _ = self.model
        return self._embedding_dim
    
    def encode(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed.
            batch_size: Batch size for encoding (larger = faster but more memory).
            show_progress_bar: Whether to show progress bar.
            
        Returns:
            Numpy array of shape (num_texts, embedding_dim) with embeddings.
        """
        if not texts:
            return np.array([])
        
        logger.info(f"Encoding {len(texts)} texts with model {self.model_name}")
        
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
        )
        
        logger.info(f"Generated embeddings: shape {embeddings.shape}")
        
        return embeddings
    
    def encode_single(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text string to embed.
            
        Returns:
            Numpy array of shape (embedding_dim,) with the embedding.
        """
        return self.encode([text])[0]


def generate_embeddings(
    chunks: List[TextChunk],
    model_name: Optional[str] = None,
    batch_size: int = 32,
) -> tuple[List[TextChunk], np.ndarray]:
    """
    Generate embeddings for a list of text chunks.
    
    This is a convenience function that extracts text from chunks,
    generates embeddings, and returns both chunks and embeddings.
    
    Args:
        chunks: List of TextChunk objects to embed.
        model_name: Name of the sentence-transformer model to use.
        batch_size: Batch size for encoding.
        
    Returns:
        Tuple of (chunks, embeddings) where embeddings is a numpy array
        of shape (num_chunks, embedding_dim).
    """
    if not chunks:
        return chunks, np.array([])
    
    # Extract texts from chunks
    texts = [chunk.text for chunk in chunks]
    
    # Generate embeddings
    model = EmbeddingModel(model_name=model_name)
    embeddings = model.encode(texts, batch_size=batch_size)
    
    logger.info(
        f"Generated embeddings for {len(chunks)} chunks. "
        f"Embedding dimension: {embeddings.shape[1]}"
    )
    
    return chunks, embeddings


if __name__ == "__main__":
    """Demo: Load model, encode sample drug interaction texts, show results."""
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    
    print("=" * 60)
    print("  PharmaVision AI — Embedding Module Demo")
    print("=" * 60)
    
    # 1. Initialize model
    print("\n🔧 Loading embedding model...")
    model = EmbeddingModel()
    print(f"   Model    : {model.model_name}")
    print(f"   Dimension: {model.embedding_dim}")
    
    # 2. Encode sample drug interaction texts
    sample_texts = [
        "Warfarin and Aspirin have a major pharmacodynamic interaction causing increased hemorrhage risk.",
        "Simvastatin and Clarithromycin interact via CYP3A4 inhibition leading to rhabdomyolysis.",
        "Metformin and Clopidogrel show minor interaction through OCT transport competition.",
        "Lithium and Ibuprofen: NSAIDs reduce renal lithium clearance causing toxicity.",
        "Fluoxetine and Tramadol co-administration risks serotonin syndrome.",
    ]
    
    print(f"\n📝 Encoding {len(sample_texts)} sample drug interaction texts...\n")
    embeddings = model.encode(sample_texts)
    print(f"   Embeddings shape: {embeddings.shape}")
    
    # 3. Show similarity matrix
    print("\n📊 Cosine Similarity Matrix:")
    print("-" * 60)
    
    # Normalize for cosine similarity
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalized = embeddings / norms
    similarity_matrix = normalized @ normalized.T
    
    labels = ["WAR+ASP", "SIM+CLA", "MET+CLO", "LIT+IBU", "FLU+TRA"]
    
    # Header
    print(f"{'':>10}", end="")
    for label in labels:
        print(f"{label:>10}", end="")
    print()
    
    # Rows
    for i, label in enumerate(labels):
        print(f"{label:>10}", end="")
        for j in range(len(labels)):
            score = similarity_matrix[i, j]
            print(f"{score:>10.3f}", end="")
        print()
    
    # 4. Show the most similar pair (excluding self-similarity)
    np.fill_diagonal(similarity_matrix, -1)
    max_idx = np.unravel_index(similarity_matrix.argmax(), similarity_matrix.shape)
    print(f"\n🔗 Most similar pair: {labels[max_idx[0]]} ↔ {labels[max_idx[1]]} "
          f"(cosine = {similarity_matrix[max_idx[0], max_idx[1]]:.4f})")
    
    print(f"\n✅ Embedding module is working correctly!")
    print("=" * 60)

