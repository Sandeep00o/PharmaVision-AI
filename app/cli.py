"""
CLI Interface for PharmaVision AI.

This module provides a command-line interface for querying drug-drug interactions.
"""

import logging
import os
import sys
from pathlib import Path
from typing import Optional

import click
from dotenv import load_dotenv

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

load_dotenv()

from ingestion.load_data import load_ddi_dataset
from graph.build_graph import build_ddi_graph
from rag.retrieval import build_vector_store
from llm.reasoning import LLMReasoner
from guardrails.safety import SafetyGuardrails
from guardrails.integration import safe_explain_drug_interaction, safe_generate_ddi_explanation

# Setup logging
logging.basicConfig(
    level=logging.WARNING,  # Less verbose for CLI
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


class PharmaVisionCLI:
    """CLI application for PharmaVision AI."""
    
    def __init__(
        self,
        data_file: Optional[Path] = None,
        vector_store_dir: Optional[Path] = None,
    ):
        """
        Initialize the CLI application.
        
        Args:
            data_file: Path to DDI dataset file.
            vector_store_dir: Optional directory with pre-built vector store.
        """
        self.data_file = data_file
        self.vector_store_dir = vector_store_dir
        self.graph = None
        self.vector_store = None
        self.llm_reasoner = None
        self.guardrails = SafetyGuardrails()
        
        # Try to initialize LLM (optional: OpenAI first, then Google Gemini)
        try:
            openai_key = os.getenv("OPENAI_API_KEY")
            google_key = os.getenv("GOOGLE_API_KEY")
            if openai_key:
                self.llm_reasoner = LLMReasoner(
                    model_name="gpt-3.5-turbo",
                    api_key=openai_key,
                    temperature=0.3,
                    provider="openai",
                )
                logger.info("LLM Reasoner initialized (OpenAI)")
            elif google_key:
                self.llm_reasoner = LLMReasoner(
                    model_name="gemini-2.0-flash",
                    api_key=google_key,
                    temperature=0.3,
                    provider="google",
                )
                logger.info("LLM Reasoner initialized (Google Gemini)")
        except Exception as e:
            logger.warning(f"LLM not available: {e}")
    
    def initialize(self) -> bool:
        """
        Initialize the system (load data, build graph, build vector store).
        
        Returns:
            True if initialization successful, False otherwise.
        """
        try:
            # Load data and build vector store
            if self.vector_store_dir and Path(self.vector_store_dir).exists():
                # Load pre-built vector store
                from rag.retrieval import VectorStore
                self.vector_store = VectorStore.load(Path(self.vector_store_dir))
                click.echo(f"✅ Loaded vector store from {self.vector_store_dir}")
            elif self.data_file and self.data_file.exists():
                # Build from dataset
                click.echo("📂 Loading dataset...")
                interactions = load_ddi_dataset(self.data_file, source_name="cli_dataset")
                
                click.echo("🏗️  Building knowledge graph...")
                self.graph = build_ddi_graph(interactions)
                
                click.echo("🔢 Generating embeddings and building vector store...")
                self.vector_store = build_vector_store(self.graph)
                
                click.echo(f"✅ System initialized with {len(interactions)} interactions")
            else:
                click.echo("❌ Error: No data file or vector store directory provided", err=True)
                return False
            
            return True
            
        except Exception as e:
            click.echo(f"❌ Error initializing system: {e}", err=True)
            logger.exception("Initialization error")
            return False
    
    def query_interaction(self, drug1: str, drug2: str) -> None:
        """
        Query interaction between two drugs.
        
        Args:
            drug1: First drug name.
            drug2: Second drug name.
        """
        if not self.vector_store:
            click.echo("❌ System not initialized. Run initialization first.", err=True)
            return
        
        click.echo(f"\n🔍 Querying interaction: {drug1.upper()} + {drug2.upper()}\n")
        
        if self.llm_reasoner:
            # Use LLM for explanation
            try:
                explanation = safe_explain_drug_interaction(
                    drug1,
                    drug2,
                    self.vector_store,
                    self.llm_reasoner,
                    graph=self.graph,
                    guardrails=self.guardrails,
                    k=5,
                )
                
                self._display_explanation(explanation)
                
            except Exception as e:
                click.echo(f"❌ Error generating explanation: {e}", err=True)
                logger.exception("Explanation error")
        else:
            # Fallback: Just show retrieved chunks
            click.echo("⚠️  LLM not available (set OPENAI_API_KEY or GOOGLE_API_KEY). Showing retrieved data:\n")
            results = self.vector_store.search_by_drugs(drug1, drug2, k=5)
            
            if not results:
                click.echo("❌ No information found for this drug combination.")
                return
            
            for i, (chunk, score) in enumerate(results, 1):
                click.echo(f"Result {i} (similarity: {score:.4f}):")
                click.echo(f"  {chunk.text[:200]}...")
                click.echo()
    
    def query_general(self, query: str) -> None:
        """
        Answer a general query.
        
        Args:
            query: User query string.
        """
        if not self.vector_store:
            click.echo("❌ System not initialized. Run initialization first.", err=True)
            return
        
        click.echo(f"\n🔍 Query: {query}\n")
        
        if self.llm_reasoner:
            try:
                explanation = safe_generate_ddi_explanation(
                    query,
                    self.vector_store,
                    self.llm_reasoner,
                    self.guardrails,
                    k=5,
                )
                
                self._display_explanation(explanation)
                
            except Exception as e:
                click.echo(f"❌ Error generating explanation: {e}", err=True)
                logger.exception("Explanation error")
        else:
            click.echo("⚠️  LLM not available. Showing retrieved data:\n")
            results = self.vector_store.search(query, k=5)
            
            if not results:
                click.echo("❌ No information found for this query.")
                return
            
            for i, (chunk, score) in enumerate(results, 1):
                click.echo(f"Result {i} (similarity: {score:.4f}):")
                click.echo(f"  {chunk.text[:200]}...")
                click.echo()
    
    def _display_explanation(self, explanation) -> None:
        """Display an explanation in a formatted way."""
        click.echo("=" * 70)
        click.echo("📋 EXPLANATION")
        click.echo("=" * 70)
        click.echo()
        
        click.echo(f"Interaction Type: {explanation.interaction_type}")
        click.echo(f"Severity: {explanation.severity}")
        click.echo()
        
        if explanation.mechanism:
            click.echo("Mechanism:")
            click.echo(f"  {explanation.mechanism}")
            click.echo()
        
        if explanation.clinical_effect:
            click.echo("Clinical Effect:")
            click.echo(f"  {explanation.clinical_effect}")
            click.echo()
        
        if explanation.recommendation:
            click.echo("Recommendation:")
            click.echo(f"  {explanation.recommendation}")
            click.echo()
        
        click.echo("Full Explanation:")
        click.echo(explanation.explanation_text)
        click.echo()
        
        if explanation.source_trace.get("num_sources", 0) > 0:
            click.echo("Source Trace:")
            for i, source in enumerate(explanation.source_trace["sources"], 1):
                click.echo(f"  {i}. Source: {source.get('source', 'unknown')} (ID: {source.get('source_id', 'unknown')})")
            click.echo()


# CLI Commands
@click.group()
@click.option(
    "--data-file",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Path to DDI dataset file (CSV/TSV)",
)
@click.option(
    "--vector-store",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Path to pre-built vector store directory",
)
@click.pass_context
def cli(ctx, data_file, vector_store):
    """PharmaVision AI - Drug-Drug Interaction Intelligence Platform."""
    ctx.ensure_object(dict)
    
    # Default to sample dataset if no file provided
    if not data_file and not vector_store:
        default_data = Path(__file__).parent.parent / "data" / "raw" / "sample_ddi_dataset.csv"
        if default_data.exists():
            data_file = default_data
    
    ctx.obj['cli'] = PharmaVisionCLI(data_file=data_file, vector_store_dir=vector_store)
    
    if not ctx.obj['cli'].initialize():
        sys.exit(1)


@cli.command()
@click.argument("drug1")
@click.argument("drug2")
@click.pass_context
def interaction(ctx, drug1, drug2):
    """Query interaction between two drugs.
    
    Example: pharmavision interaction aspirin warfarin
    """
    ctx.obj['cli'].query_interaction(drug1, drug2)


@cli.command()
@click.argument("query", nargs=-1)
@click.pass_context
def query(ctx, query):
    """Answer a general query about drug interactions.
    
    Example: pharmavision query "What are the major interactions with warfarin?"
    """
    query_str = " ".join(query)
    if not query_str:
        click.echo("❌ Error: Query cannot be empty", err=True)
        return
    
    ctx.obj['cli'].query_general(query_str)


@cli.command()
@click.pass_context
def stats(ctx):
    """Show system statistics."""
    cli_app = ctx.obj['cli']
    
    if not cli_app.vector_store:
        click.echo("❌ System not initialized", err=True)
        return
    
    click.echo("📊 System Statistics")
    click.echo("=" * 70)
    click.echo(f"Total chunks in vector store: {len(cli_app.vector_store.chunks)}")
    if cli_app.graph:
        click.echo(f"Total drugs in knowledge graph: {cli_app.graph.num_drugs}")
        click.echo(f"Total interactions in knowledge graph: {cli_app.graph.num_interactions}")
    click.echo(f"LLM available: {'Yes (' + cli_app.llm_reasoner.provider + ')' if cli_app.llm_reasoner else 'No (set OPENAI_API_KEY or GOOGLE_API_KEY)'}")
    click.echo()


if __name__ == "__main__":
    cli()
