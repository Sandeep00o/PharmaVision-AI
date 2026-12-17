"""
Vector Retrieval Module for RAG.

This module provides Numpy-based semantic search over embedded text chunks.
All retrieval is strictly grounded to source graph data - no hallucinations.
Replaced FAISS with Numpy to resolve crash issues on Mac M-series chips.
"""

import logging
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import pickle

import numpy as np

from rag.chunking import TextChunk
from rag.embeddings import EmbeddingModel, generate_embeddings

logger = logging.getLogger(__name__)


class VectorStore:
    """
    Numpy-based vector store for semantic search over DDI chunks.
    
    This class provides:
    - Storage of embedded text chunks
    - Semantic search (cosine similarity via dot product)
    - Metadata filtering
    - Persistence (save/load)
    
    All retrieved chunks are strictly grounded to source data.
    """
    
    def __init__(
        self,
        chunks: Optional[List[TextChunk]] = None,
        embeddings: Optional[np.ndarray] = None,
        embedding_model: Optional[EmbeddingModel] = None,
    ):
        """
        Initialize the vector store.
        
        Args:
            chunks: Optional list of TextChunk objects to store.
            embeddings: Optional pre-computed embeddings (must match chunks).
            embedding_model: Optional EmbeddingModel (used if embeddings not provided).
        """
        self.chunks: List[TextChunk] = chunks or []
        self.embedding_model = embedding_model or EmbeddingModel()
        self.embeddings: Optional[np.ndarray] = None
        
        if chunks:
            if embeddings is not None:
                self._build_index(embeddings)
            else:
                # Generate embeddings if not provided
                logger.info("Generating embeddings for chunks...")
                _, embeddings = generate_embeddings(chunks, model_name=self.embedding_model.model_name)
                self._build_index(embeddings)
    
    def _normalize(self, v: np.ndarray) -> np.ndarray:
        """Normalize vectors to unit length for cosine similarity."""
        norm = np.linalg.norm(v, axis=1, keepdims=True)
        # Avoid division by zero
        norm[norm == 0] = 1e-10
        return v / norm

    def _build_index(self, embeddings: np.ndarray) -> None:
        """
        Store embeddings.
        
        Args:
            embeddings: Numpy array of shape (num_chunks, embedding_dim).
        """
        if len(embeddings) == 0:
            logger.warning("No embeddings provided, creating empty store")
            self.embeddings = np.zeros((0, 0))
            return
        
        num_chunks, embedding_dim = embeddings.shape
        
        # Normalize embeddings for cosine similarity
        self.embeddings = self._normalize(embeddings)
        
        logger.info(
            f"Built Numpy vector store with {num_chunks} chunks, "
            f"embedding dimension: {embedding_dim}"
        )
    
    def add_chunks(
        self,
        chunks: List[TextChunk],
        embeddings: Optional[np.ndarray] = None,
    ) -> None:
        """
        Add new chunks to the vector store.
        
        Args:
            chunks: List of TextChunk objects to add.
            embeddings: Optional pre-computed embeddings.
        """
        if embeddings is None:
            logger.info(f"Generating embeddings for {len(chunks)} new chunks...")
            _, embeddings = generate_embeddings(
                chunks,
                model_name=self.embedding_model.model_name
            )
        
        # Normalize embeddings
        embeddings = self._normalize(embeddings)
        
        # Add to store
        if self.embeddings is None or len(self.embeddings) == 0:
            self.embeddings = embeddings
        else:
            self.embeddings = np.vstack([self.embeddings, embeddings])
        
        # Add chunks to list
        self.chunks.extend(chunks)
        
        logger.info(f"Added {len(chunks)} chunks. Total chunks: {len(self.chunks)}")
    
    def search(
        self,
        query: str,
        k: int = 5,
        filter_metadata: Optional[Dict] = None,
    ) -> List[Tuple[TextChunk, float]]:
        """
        Perform semantic search over the vector store.
        
        Args:
            query: Query text to search for.
            k: Number of results to return.
            filter_metadata: Optional metadata filter (e.g., {"severity": "major"}).
                            Only chunks matching ALL filter criteria are returned.
        
        Returns:
            List of tuples (chunk, similarity_score) sorted by relevance.
            Similarity scores are in [-1, 1] range (cosine similarity).
        """
        if self.embeddings is None or len(self.chunks) == 0 or k <= 0:
            logger.warning("Vector store is empty, returning no results")
            return []
        
        # Generate query embedding
        query_embedding = self.embedding_model.encode_single(query)
        # Reshape for broadcast
        query_embedding = query_embedding.reshape(1, -1)
        # Normalize
        query_embedding = self._normalize(query_embedding)
        
        # Compute cosine similarity (dot product of normalized vectors)
        # Shape: (1, embedding_dim) x (embedding_dim, num_chunks) -> (1, num_chunks)
        # Note: self.embeddings is (num_chunks, embedding_dim)
        similarities = np.dot(self.embeddings, query_embedding.T).flatten()
        
        # Apply metadata filter BEFORE top-k selection so matching candidates aren't dropped
        if filter_metadata:
            candidate_indices = [
                idx for idx, chunk in enumerate(self.chunks)
                if self._matches_filter(chunk, filter_metadata)
            ]
            if not candidate_indices:
                logger.info(f"Search for '{query[:50]}...' returned 0 results after metadata filtering")
                return []
            candidate_sims = similarities[candidate_indices]
            top_n = min(k, len(candidate_indices))
            if top_n == len(candidate_indices):
                local_top = np.argsort(candidate_sims)[::-1]
            else:
                part = np.argpartition(candidate_sims, -top_n)[-top_n:]
                local_top = part[np.argsort(candidate_sims[part])[::-1]]
            top_k_indices = [candidate_indices[i] for i in local_top]
        else:
            top_n = min(k, len(self.chunks))
            if top_n == len(self.chunks):
                top_k_indices = np.argsort(similarities)[::-1]
            else:
                part = np.argpartition(similarities, -top_n)[-top_n:]
                top_k_indices = part[np.argsort(similarities[part])[::-1]]
        
        # Build results
        results: List[Tuple[TextChunk, float]] = [
            (self.chunks[idx], float(similarities[idx]))
            for idx in top_k_indices
        ]
        
        logger.info(f"Search for '{query[:50]}...' returned {len(results)} results")
        
        return results
    
    def _matches_filter(self, chunk: TextChunk, filter_metadata: Dict) -> bool:
        """
        Check if a chunk matches the metadata filter.
        
        Args:
            chunk: TextChunk to check.
            filter_metadata: Filter criteria (all must match).
            
        Returns:
            True if chunk matches all filter criteria.
        """
        for key, value in filter_metadata.items():
            chunk_value = chunk.metadata.get(key)
            
            # Handle case-insensitive string comparison
            if isinstance(value, str) and isinstance(chunk_value, str):
                if value.lower() != chunk_value.lower():
                    return False
            elif chunk_value != value:
                return False
        
        return True
    
    def search_by_drugs(
        self,
        drug1: str,
        drug2: Optional[str] = None,
        k: int = 5,
    ) -> List[Tuple[TextChunk, float]]:
        """
        Search for interactions involving specific drug(s).
        
        This is a convenience method that constructs a query and searches.
        
        Args:
            drug1: First drug name.
            drug2: Optional second drug name (searches for specific pair).
            k: Number of results to return.
            
        Returns:
            List of tuples (chunk, similarity_score).
        """
        if drug2:
            query = f"{drug1} and {drug2} drug interaction"
        else:
            query = f"{drug1} drug interactions"
        
        return self.search(query, k=k)
    
    def get_all_chunks(self) -> List[TextChunk]:
        """Get all chunks in the vector store."""
        return self.chunks.copy()
    
    def save(self, directory: Path) -> None:
        """
        Save the vector store to disk.
        
        Args:
            directory: Directory where to save the index and chunks.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        
        # Save embeddings (as .npy)
        if self.embeddings is not None:
            embeddings_path = directory / "embeddings.npy"
            np.save(embeddings_path, self.embeddings)
            logger.info(f"Saved embeddings to {embeddings_path}")
        
        # Save chunks and metadata
        chunks_path = directory / "chunks.pkl"
        with open(chunks_path, "wb") as f:
            pickle.dump(self.chunks, f)
        logger.info(f"Saved chunks to {chunks_path}")
        
        # Save model name
        model_path = directory / "model_name.txt"
        model_path.write_text(self.embedding_model.model_name)
        logger.info(f"Saved model name to {model_path}")
    
    @classmethod
    def load(cls, directory: Path) -> "VectorStore":
        """
        Load a vector store from disk.
        
        Args:
            directory: Directory containing saved index and chunks.
            
        Returns:
            Loaded VectorStore instance.
        """
        directory = Path(directory)
        
        # Load model name
        model_path = directory / "model_name.txt"
        if model_path.exists():
            model_name = model_path.read_text().strip()
        else:
            model_name = None
        
        embedding_model = EmbeddingModel(model_name=model_name)
        
        # Load chunks
        chunks_path = directory / "chunks.pkl"
        with open(chunks_path, "rb") as f:
            chunks = pickle.load(f)
        logger.info(f"Loaded {len(chunks)} chunks from {chunks_path}")
        
        # Load embeddings (Numpy)
        embeddings_path = directory / "embeddings.npy"
        embeddings = None
        
        # Fallback for migration: If embeddings.npy doesn't exist but faiss.index does,
        # we can't easily load from faiss without the library.
        # So we'll have to rely on regeneration if only faiss.index exists.
        
        if embeddings_path.exists():
            embeddings = np.load(embeddings_path)
            logger.info(f"Loaded embeddings from {embeddings_path}")
        else:
            logger.warning("No saved embeddings found. They will be regenerated if needed.")
        
        # Create vector store
        store = cls(chunks=[], embedding_model=embedding_model)
        store.chunks = chunks
        
        if embeddings is not None:
             store._build_index(embeddings)
        elif chunks:
             # Force regeneration if chunks exist but embeddings don't
             # This handles the migration case where FAISS index existed but we deleted it (or can't read it)
             # But we still have chunks.
             logger.info("Regenerating embeddings for loaded chunks...")
             _, embeddings = generate_embeddings(chunks, model_name=model_name)
             store._build_index(embeddings)
        
        return store


def build_vector_store(
    graph,
    embedding_model_name: Optional[str] = None,
    include_drug_summaries: bool = False,
) -> VectorStore:
    """
    Build a vector store from a DDI graph.
    
    This is a convenience function that:
    1. Converts graph to text chunks
    2. Generates embeddings
    3. Creates and returns a VectorStore
    
    Args:
        graph: DrugInteractionGraph to convert.
        embedding_model_name: Optional sentence-transformer model name.
        include_drug_summaries: Whether to include drug summary chunks.
        
    Returns:
        VectorStore ready for semantic search.
    """
    from rag.chunking import create_chunks_from_graph
    
    logger.info("Building vector store from graph...")
    
    # Create chunks
    chunks = create_chunks_from_graph(graph, include_drug_summaries=include_drug_summaries)
    
    # Create embedding model
    # We pass it to VectorStore which will generate embeddings if needed
    # But generate_embeddings returns both, so we can pass them in to avoid double work
    
    _, embeddings = generate_embeddings(
        chunks,
        model_name=embedding_model_name,
    )
    
    embedding_model = EmbeddingModel(model_name=embedding_model_name)

    # Create vector store
    store = VectorStore(
        chunks=chunks,
        embeddings=embeddings,
        embedding_model=embedding_model,
    )
    
    logger.info(f"Vector store built with {len(chunks)} chunks")
    
    return store
