"""Tests for RAG chunking and NumPy VectorStore retrieval."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from graph.build_graph import build_ddi_graph
from ingestion.data_model import DrugInteraction, InteractionType, Severity
from rag.chunking import TextChunk, create_chunks_from_graph, format_interaction_chunk
from rag.retrieval import VectorStore


class FakeEmbeddingModel:
    """Deterministic lightweight embedding stub avoiding model downloads."""

    model_name = "fake-embedding-model"

    def encode_single(self, text: str) -> np.ndarray:
        t = text.lower()
        if "warfarin" in t:
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if "simvastatin" in t:
            return np.array([0.0, 1.0, 0.0], dtype=np.float32)
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)


def test_create_chunks_from_graph():
    interactions = [
        DrugInteraction(
            drug1_name="ASPIRIN",
            drug2_name="WARFARIN",
            interaction_type=InteractionType.PHARMACODYNAMIC,
            severity=Severity.MAJOR,
            mechanism="Additive antiplatelet effect",
            clinical_effect="Bleeding risk",
            recommendation="Avoid combination",
            source="test",
            source_id="0",
        ),
        DrugInteraction(
            drug1_name="SIMVASTATIN",
            drug2_name="CLARITHROMYCIN",
            interaction_type=InteractionType.PHARMACOKINETIC,
            severity=Severity.MODERATE,
            mechanism="CYP3A4 inhibition",
            source="test",
            source_id="1",
        ),
    ]
    graph = build_ddi_graph(interactions)
    chunks = create_chunks_from_graph(graph, include_drug_summaries=True)

    interaction_chunks = [c for c in chunks if c.chunk_type == "interaction"]
    summary_chunks = [c for c in chunks if c.chunk_type == "drug_summary"]
    assert len(interaction_chunks) == 2
    assert len(summary_chunks) == 4
    formatted = format_interaction_chunk("ASPIRIN", "WARFARIN", {"severity": "major", "interaction_type": "pd"})
    assert "ASPIRIN and WARFARIN" in formatted


def test_vector_store_search_and_pre_filtering():
    chunks = [
        TextChunk(
            text="Warfarin and Aspirin major bleeding",
            metadata={"drug1": "ASPIRIN", "drug2": "WARFARIN", "severity": "major"},
            chunk_id="c0",
            chunk_type="interaction",
        ),
        TextChunk(
            text="Warfarin and Ibuprofen moderate bleeding",
            metadata={"drug1": "IBUPROFEN", "drug2": "WARFARIN", "severity": "moderate"},
            chunk_id="c1",
            chunk_type="interaction",
        ),
        TextChunk(
            text="Simvastatin and Clarithromycin minor note",
            metadata={"drug1": "CLARITHROMYCIN", "drug2": "SIMVASTATIN", "severity": "minor"},
            chunk_id="c2",
            chunk_type="interaction",
        ),
    ]
    embeddings = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    store = VectorStore(chunks=chunks, embeddings=embeddings, embedding_model=FakeEmbeddingModel())

    # Top-1 unfiltered returns c0 (major), but filtering for minor with k=1 should STILL find c2
    unfiltered = store.search("warfarin", k=1)
    assert len(unfiltered) == 1
    assert unfiltered[0][0].chunk_id == "c0"

    filtered = store.search("warfarin", k=1, filter_metadata={"severity": "minor"})
    assert len(filtered) == 1
    assert filtered[0][0].chunk_id == "c2"


def test_vector_store_save_and_load(tmp_path):
    chunks = [
        TextChunk(
            text="Warfarin and Aspirin",
            metadata={"severity": "major"},
            chunk_id="c0",
            chunk_type="interaction",
        )
    ]
    embeddings = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    store = VectorStore(chunks=chunks, embeddings=embeddings, embedding_model=FakeEmbeddingModel())
    store.save(tmp_path)

    assert (tmp_path / "chunks.pkl").exists()
    assert (tmp_path / "embeddings.npy").exists()
    assert (tmp_path / "model_name.txt").read_text() == "fake-embedding-model"

    with patch("rag.retrieval.EmbeddingModel", return_value=FakeEmbeddingModel()):
        loaded = VectorStore.load(tmp_path)
    assert len(loaded.chunks) == 1
    assert loaded.embeddings.shape == (1, 3)
