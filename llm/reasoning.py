"""
LLM Reasoning Module.

This module handles LLM integration for generating explanations from
retrieved RAG chunks. All reasoning is strictly grounded to retrieved
context - no generic medical knowledge.
"""

import logging
import os
import itertools
from typing import List, Optional, Dict, Any
from dataclasses import dataclass
from tenacity import retry, stop_after_attempt, wait_random_exponential, retry_if_exception_type

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    OpenAI = None

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    genai = None

try:
    import boto3
    import json
    BEDROCK_AVAILABLE = True
except ImportError:
    BEDROCK_AVAILABLE = False
    boto3 = None
    json = None

from rag.chunking import TextChunk
from rag.retrieval import VectorStore
from llm.prompts import (
    format_ddi_explanation_prompt,
    format_ddi_query_prompt,
    extract_source_trace,
)

logger = logging.getLogger(__name__)


@dataclass
class DDIExplanation:
    """
    Structured explanation of a drug-drug interaction.
    
    Attributes:
        interaction_type: Type of interaction (PK, PD, etc.).
        severity: Severity level (Major, Moderate, etc.).
        mechanism: How the interaction occurs.
        clinical_effect: Clinical consequences.
        recommendation: Clinical recommendation.
        explanation_text: Full natural language explanation.
        source_trace: Information about source chunks used.
        confidence: Confidence level (if available).
        drugs: List of drugs involved in this specific interaction.
    """
    
    interaction_type: str
    severity: str
    mechanism: str
    clinical_effect: str
    recommendation: str
    explanation_text: str
    source_trace: Dict[str, Any]
    confidence: Optional[float] = None
    drugs: Optional[List[str]] = None
    estimated_duration: Optional[str] = None


class LLMReasoner:
    """
    LLM reasoning engine for generating explanations from retrieved context.
    
    This class provides a clean interface for LLM-based reasoning that is
    strictly grounded to retrieved RAG chunks. Supports OpenAI, Google Gemini, and AWS Bedrock.
    """
    
    def __init__(
        self,
        model_name: str = "gpt-3.5-turbo",
        api_key: Optional[str] = None,
        temperature: float = 0.3,
        provider: str = "openai", # "openai", "google", or "bedrock"
        aws_access_key_id: Optional[str] = None,
        aws_secret_access_key: Optional[str] = None,
        aws_region: str = "us-east-1",
    ):
        """
        Initialize the LLM reasoner.
        
        Args:
            model_name: Model name (e.g., "gpt-3.5-turbo", "anthropic.claude-3-sonnet-20240229-v1:0").
            api_key: API key for OpenAI/Google.
            temperature: Sampling temperature.
            provider: "openai", "google", or "bedrock".
            aws_access_key_id: AWS Access Key (for Bedrock).
            aws_secret_access_key: AWS Secret Key (for Bedrock).
            aws_region: AWS Region (default us-east-1 for Bedrock).
        """
        self.model_name = model_name
        self.temperature = temperature
        self.provider = provider
        
        # Auto-detect provider if model name is specific
        if "gemini" in model_name.lower():
            self.provider = "google"
        elif "claude" in model_name.lower() or "bedrock" in provider.lower():
            self.provider = "bedrock"
            # Set default model if generic name used
            if model_name == "bedrock-claude":
                 self.model_name = "anthropic.claude-3-sonnet-20240229-v1:0"
            
        if self.provider == "openai":
            if not OPENAI_AVAILABLE:
                raise ImportError("OpenAI library not installed. pip install openai")
            
            api_key = api_key or os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OpenAI API key not provided.")
            self.client = OpenAI(api_key=api_key)
            
        elif self.provider == "google":
            if not GEMINI_AVAILABLE:
                raise ImportError("Google Generative AI library not installed. pip install google-generativeai")
            
            api_key = api_key or os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError("Google API key not provided.")
            
            genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel(model_name)

        elif self.provider == "bedrock":
            if not BEDROCK_AVAILABLE:
                raise ImportError("Boto3 library not installed. pip install boto3")
            
            aws_access_key_id = aws_access_key_id or os.getenv("AWS_ACCESS_KEY_ID")
            aws_secret_access_key = aws_secret_access_key or os.getenv("AWS_SECRET_ACCESS_KEY")
            aws_region = aws_region or os.getenv("AWS_DEFAULT_REGION", "us-east-1")
            
            if not aws_access_key_id or not aws_secret_access_key:
                 raise ValueError("AWS credentials not provided for Bedrock.")
            
            self.bedrock_client = boto3.client(
                service_name='bedrock-runtime',
                region_name=aws_region,
                aws_access_key_id=aws_access_key_id,
                aws_secret_access_key=aws_secret_access_key
            )
            
        logger.info(f"Initialized LLMReasoner with model: {self.model_name} ({self.provider})")
    
    @retry(
        wait=wait_random_exponential(min=1, max=60), 
        stop=stop_after_attempt(6),
        retry=retry_if_exception_type(Exception),
        reraise=True
    )
    def generate(
        self,
        prompt: str,
        max_tokens: int = 1000,
    ) -> str:
        """
        Generate text from a prompt using the LLM.
        
        Args:
            prompt: Prompt text.
            max_tokens: Maximum tokens to generate.
            
        Returns:
            Generated text response.
        """
        try:
            if self.provider == "openai":
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": "You are a helpful clinical pharmacist assistant."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=self.temperature,
                    max_tokens=max_tokens,
                )
                generated_text = response.choices[0].message.content.strip()
                
            elif self.provider == "google":
                generation_config = genai.types.GenerationConfig(
                    temperature=self.temperature,
                    max_output_tokens=max_tokens,
                )
                
                response = self.model.generate_content(
                    prompt,
                    generation_config=generation_config
                )
                generated_text = response.text.strip()

            elif self.provider == "bedrock":
                # Prepare payload for Claude 3 (Messages API)
                body = json.dumps({
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": max_tokens,
                    "temperature": self.temperature,
                    "messages": [
                        {
                            "role": "user",
                            "content": [{"type": "text", "text": prompt}]
                        }
                    ],
                    "system": "You are a helpful clinical pharmacist assistant."
                })
                
                response = self.bedrock_client.invoke_model(
                    body=body,
                    modelId=self.model_name,
                    accept='application/json',
                    contentType='application/json'
                )
                
                response_body = json.loads(response.get('body').read())
                generated_text = response_body.get('content')[0].get('text').strip()
            
            logger.info(f"Generated {len(generated_text)} characters from LLM")
            return generated_text
            
        except Exception as e:
            logger.error(f"Error generating from LLM: {e}")
            raise
    
    def explain_interaction(
        self,
        query: str,
        retrieved_chunks: List[TextChunk],
        kg_severity: str = "Unknown",
        kg_interaction_type: str = "Unknown",
        symptoms: str = "None reported",
        max_tokens: int = 1000,
    ) -> DDIExplanation:
        """
        Generate a structured explanation from retrieved chunks.
        
        Args:
            query: User query about the interaction.
            retrieved_chunks: List of TextChunk objects from RAG retrieval.
            kg_severity: Severity from Knowledge Graph.
            kg_interaction_type: Interaction type from Knowledge Graph.
            symptoms: Patient reported symptoms.
            max_tokens: Maximum tokens to generate.
            
        Returns:
            DDIExplanation object with structured explanation.
        """
        if not retrieved_chunks:
            return DDIExplanation(
                interaction_type=kg_interaction_type if kg_interaction_type != "Unknown" else "Unknown",
                severity=kg_severity if kg_severity != "Unknown" else "Unknown",
                mechanism="No information available in source data.",
                clinical_effect="No information available in source data.",
                recommendation="Consult a healthcare provider.",
                explanation_text=f"No relevant text found in knowledge base. However, Knowledge Graph indicates Severity: {kg_severity}, Type: {kg_interaction_type}.",
                source_trace={"num_sources": 0, "sources": []},
            )
        
        symptoms_text = symptoms.strip() if isinstance(symptoms, str) and symptoms.strip() else "None reported"
        
        # Format prompt
        prompt = format_ddi_explanation_prompt(
            query, 
            retrieved_chunks,
            kg_severity=kg_severity,
            kg_interaction_type=kg_interaction_type,
            symptoms=symptoms_text
        )
        
        # Generate explanation
        explanation_text = self.generate(prompt, max_tokens=max_tokens)
        
        # Extract source trace
        source_trace = extract_source_trace(retrieved_chunks)
        
        # Parse structured fields from explanation (simple extraction)
        interaction_type = self._extract_field(explanation_text, "INTERACTION TYPE")
        severity = self._extract_field(explanation_text, "SEVERITY")
        mechanism = self._extract_field(explanation_text, "MECHANISM")
        clinical_effect = self._extract_field(explanation_text, "CLINICAL EFFECT")
        recommendation = self._extract_field(explanation_text, "RECOMMENDATION")
        estimated_duration = self._extract_field(explanation_text, "ESTIMATED DURATION")
        
        return DDIExplanation(
            interaction_type=interaction_type or "Unknown",
            severity=severity or "Unknown",
            mechanism=mechanism or "Not available in source data.",
            clinical_effect=clinical_effect or "Not available in source data.",
            recommendation=recommendation or "Consult a healthcare provider.",
            estimated_duration=estimated_duration or "Duration varies. Consult a provider.",
            explanation_text=explanation_text,
            source_trace=source_trace,
        )
    
    def _extract_field(self, text: str, field_name: str) -> Optional[str]:
        """Simple field extraction from text."""
        lines = text.split("\n")
        for i, line in enumerate(lines):
            if field_name.lower() in line.lower() and ":" in line:
                value = line.split(":", 1)[1].strip()
                if not value or value == "":
                    for j in range(i + 1, min(i + 3, len(lines))):
                        next_line = lines[j].strip()
                        if next_line and not next_line[0].isdigit() and ":" not in next_line:
                            value += " " + next_line
                        else:
                            break
                return value if value else None
        return None
    
    def answer_query(
        self,
        query: str,
        retrieved_chunks: List[TextChunk],
        max_tokens: int = 1000,
    ) -> str:
        """Answer a general query using retrieved chunks."""
        if not retrieved_chunks:
            return "I don't have information about this in my knowledge base. Please consult a healthcare provider."
        
        prompt = format_ddi_query_prompt(query, retrieved_chunks)
        return self.generate(prompt, max_tokens=max_tokens)


def generate_ddi_explanation(
    query: str,
    vector_store: VectorStore,
    llm_reasoner: LLMReasoner,
    kg_severity: str = "Unknown",
    kg_interaction_type: str = "Unknown",
    symptoms: str = "None reported",
    k: int = 5,
) -> DDIExplanation:
    """Complete pipeline: RAG retrieval → LLM reasoning → Explanation."""
    results = vector_store.search(query, k=k)
    retrieved_chunks = [chunk for chunk, _ in results]
    
    logger.info(f"Retrieved {len(retrieved_chunks)} chunks for query: {query[:50]}...")
    
    # Update KG values from chunks if they are "Unknown" (Patch for UI Header)
    if retrieved_chunks and (kg_severity == "Unknown" or kg_interaction_type == "Unknown"):
         top_chunk = retrieved_chunks[0]
         # Use metadata from top chunk if available
         if kg_severity == "Unknown":
             kg_severity = top_chunk.metadata.get("severity", "Unknown")
         if kg_interaction_type == "Unknown":
             kg_interaction_type = top_chunk.metadata.get("interaction_type", "Unknown")
    
    return llm_reasoner.explain_interaction(
        query, 
        retrieved_chunks,
        kg_severity=kg_severity,
        kg_interaction_type=kg_interaction_type,
        symptoms=symptoms
    )


def explain_drug_interaction(
    drug1: str,
    drug2: str,
    vector_store: VectorStore,
    llm_reasoner: LLMReasoner,
    kg_severity: str = "Unknown",
    kg_interaction_type: str = "Unknown",
    symptoms: str = "None reported",
    k: int = 5,
) -> DDIExplanation:
    """Explain interaction between two specific drugs."""
    query = f"What happens if I take {drug1} with {drug2}? What is the interaction?"
    
    explanation = generate_ddi_explanation(
        query, 
        vector_store, 
        llm_reasoner, 
        kg_severity=kg_severity, 
        kg_interaction_type=kg_interaction_type, 
        symptoms=symptoms,
        k=k
    )
    # Add drugs metadata to the object
    explanation.drugs = [drug1, drug2]
    return explanation


def analyze_multi_drug_interaction(
    drug_list: List[str],
    vector_store: VectorStore,
    llm_reasoner: LLMReasoner,
    symptoms: str = "None reported",
    k: int = 5,
    graph: Optional[Any] = None,
) -> List[DDIExplanation]:
    """
    Analyze interactions between multiple drugs (pairwise).
    
    Args:
        drug_list: List of drug names.
        vector_store: VectorStore instance.
        llm_reasoner: LLMReasoner instance.
        symptoms: Patient symptoms.
        k: Number of chunks per query.
        graph: Optional DrugInteractionGraph for ground-truth severity/type lookup.
        
    Returns:
        List of DDIExplanation objects, sorted by severity.
    """
    drug_list = [d.strip() for d in drug_list if d.strip()]
    if len(drug_list) < 2:
        return []
        
    explanations = []
    
    # Generate all unique pairs
    for drug1, drug2 in itertools.combinations(drug_list, 2):
        logger.info(f"Analyzing pair: {drug1} + {drug2}")
        
        kg_severity = "Unknown"
        kg_interaction_type = "Unknown"
        if graph is not None:
            try:
                edge_data = graph.get_interaction(drug1, drug2)
                if edge_data:
                    kg_severity = edge_data.get("severity", "Unknown")
                    kg_interaction_type = edge_data.get("interaction_type", "Unknown")
            except Exception as e:
                logger.warning(f"Graph lookup failed for {drug1} + {drug2}: {e}")
        
        explanation = explain_drug_interaction(
            drug1, drug2, 
            vector_store, 
            llm_reasoner,
            kg_severity=kg_severity,
            kg_interaction_type=kg_interaction_type,
            symptoms=symptoms,
            k=k
        )
        explanations.append(explanation)
        
    # Sort by severity (Contraindicated > Major/Severe > Moderate > Minor > Unknown)
    severity_rank = {
        "contraindicated": 4,
        "major": 3, "severe": 3,
        "moderate": 2,
        "minor": 1,
        "unknown": 0
    }
    
    explanations.sort(
        key=lambda x: severity_rank.get(x.severity.lower().split()[0], 0) if x.severity else 0, 
        reverse=True
    )
    
    return explanations
