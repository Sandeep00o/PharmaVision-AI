#!/usr/bin/env python3
"""
Build and persist the NumPy VectorStore cache from a cleaned DDI dataset.

Usage:
    python scripts/build_vector_store.py
"""

import argparse
import logging
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from graph.build_graph import build_ddi_graph
from ingestion.load_data import load_ddi_dataset
from rag.retrieval import build_vector_store

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build VectorStore cache from DDI CSV")
    parser.add_argument(
        "--input",
        type=Path,
        default=project_root / "data" / "cleaned" / "combined_ddi_dataset.csv",
        help="Input cleaned DDI CSV path",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "data" / "vector_store_cache",
        help="Output directory for embeddings.npy, chunks.pkl, model_name.txt",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Optional SentenceTransformer model name (default: all-MiniLM-L6-v2)",
    )
    args = parser.parse_args()

    interactions = load_ddi_dataset(args.input, source_name=args.input.stem)
    graph = build_ddi_graph(interactions)
    store = build_vector_store(graph, embedding_model_name=args.model_name)
    store.save(args.output_dir)
    print(f"Saved vector store ({len(store.chunks)} chunks) to {args.output_dir}")


if __name__ == "__main__":
    main()
