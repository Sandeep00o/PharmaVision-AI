"""
Guardrails & Safety Module.

This module provides:
1. Input validation and sanitization
2. Output validation and safety checks
3. Medical disclaimers
4. Fail-safe behavior for missing data
5. Error handling and graceful degradation
"""

import logging
import re
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass

from llm.reasoning import DDIExplanation
from utils.helpers import normalize_drug_name

logger = logging.getLogger(__name__)


# Medical disclaimer that must be included in all outputs
MEDICAL_DISCLAIMER = """
⚠️ IMPORTANT MEDICAL DISCLAIMER:
This information is for educational and informational purposes only and is NOT a substitute 
for professional medical advice, diagnosis, or treatment. Always seek the advice of your 
physician or other qualified health provider with any questions you may have regarding 
a medical condition or medication. Never disregard professional medical advice or delay 
in seeking it because of information provided by this system.

This system provides information based on available data sources and should be verified 
with authoritative medical references. The information may not be complete, up-to-date, 
or applicable to your specific situation.
"""


@dataclass
class ValidationResult:
    """Result of a validation check."""
    
    is_valid: bool
    error_message: Optional[str] = None
    warnings: List[str] = None
    
    def __post_init__(self):
        if self.warnings is None:
            self.warnings = []


class SafetyGuardrails:
    """
    Comprehensive safety guardrails for PharmaVision AI.
    
    This class provides:
    - Input validation and sanitization
    - Output validation
    - Safety checks
    - Fail-safe behavior
    """
    
    def __init__(
        self,
        max_query_length: int = 500,
        max_drug_name_length: int = 100,
        require_disclaimer: bool = True,
    ):
        """
        Initialize safety guardrails.
        
        Args:
            max_query_length: Maximum allowed query length.
            max_drug_name_length: Maximum allowed drug name length.
            require_disclaimer: Whether to require medical disclaimer in outputs.
        """
        self.max_query_length = max_query_length
        self.max_drug_name_length = max_drug_name_length
        self.require_disclaimer = require_disclaimer
        
        logger.info("SafetyGuardrails initialized")
    
    def validate_input(
        self,
        query: Optional[str] = None,
        drug1: Optional[str] = None,
        drug2: Optional[str] = None,
    ) -> ValidationResult:
        """
        Validate user input (query and/or drug names).
        
        Args:
            query: User query string.
            drug1: First drug name.
            drug2: Second drug name.
            
        Returns:
            ValidationResult indicating if input is valid.
        """
        errors = []
        warnings = []
        
        # Validate query
        if query:
            query_result = self.validate_query(query)
            if not query_result.is_valid:
                errors.extend(query_result.error_message.split("; ") if query_result.error_message else [])
            warnings.extend(query_result.warnings)
        
        # Validate drug names (check even if empty string to catch empty input)
        if drug1 is not None:
            drug1_result = self.validate_drug_name(drug1)
            if not drug1_result.is_valid:
                errors.append(f"Drug 1: {drug1_result.error_message}")
            warnings.extend(drug1_result.warnings)
        
        if drug2 is not None:
            drug2_result = self.validate_drug_name(drug2)
            if not drug2_result.is_valid:
                errors.append(f"Drug 2: {drug2_result.error_message}")
            warnings.extend(drug2_result.warnings)
        
        # Check if both drugs are the same
        if drug1 and drug2:
            if normalize_drug_name(drug1) == normalize_drug_name(drug2):
                errors.append("Drug 1 and Drug 2 cannot be the same")
        
        is_valid = len(errors) == 0
        
        return ValidationResult(
            is_valid=is_valid,
            error_message="; ".join(errors) if errors else None,
            warnings=warnings,
        )
    
    def validate_query(self, query: str) -> ValidationResult:
        """
        Validate a user query.
        
        Args:
            query: Query string to validate.
            
        Returns:
            ValidationResult.
        """
        if not query or not isinstance(query, str):
            return ValidationResult(
                is_valid=False,
                error_message="Query must be a non-empty string",
            )
        
        query = query.strip()
        
        if len(query) == 0:
            return ValidationResult(
                is_valid=False,
                error_message="Query cannot be empty",
            )
        
        if len(query) > self.max_query_length:
            return ValidationResult(
                is_valid=False,
                error_message=f"Query exceeds maximum length of {self.max_query_length} characters",
            )
        
        # Check for potentially harmful content (basic check)
        harmful_patterns = [
            r"<script",  # XSS attempts
            r"javascript:",  # JavaScript injection
            r"on\w+\s*=",  # Event handlers
        ]
        
        for pattern in harmful_patterns:
            if re.search(pattern, query, re.IGNORECASE):
                return ValidationResult(
                    is_valid=False,
                    error_message="Query contains potentially harmful content",
                )
        
        return ValidationResult(is_valid=True)
    
    def validate_drug_name(self, drug_name: str) -> ValidationResult:
        """
        Validate a drug name.
        
        Args:
            drug_name: Drug name to validate.
            
        Returns:
            ValidationResult.
        """
        if not drug_name or not isinstance(drug_name, str):
            return ValidationResult(
                is_valid=False,
                error_message="Drug name must be a non-empty string",
            )
        
        drug_name = drug_name.strip()
        
        if len(drug_name) == 0:
            return ValidationResult(
                is_valid=False,
                error_message="Drug name cannot be empty",
            )
        
        if len(drug_name) > self.max_drug_name_length:
            return ValidationResult(
                is_valid=False,
                error_message=f"Drug name exceeds maximum length of {self.max_drug_name_length} characters",
            )
        
        # Check for potentially harmful content
        harmful_patterns = [
            r"<script",
            r"javascript:",
            r"on\w+\s*=",
        ]
        
        for pattern in harmful_patterns:
            if re.search(pattern, drug_name, re.IGNORECASE):
                return ValidationResult(
                    is_valid=False,
                    error_message="Drug name contains potentially harmful content",
                )
        
        # Warning if drug name looks unusual
        warnings = []
        if len(drug_name) < 2:
            warnings.append("Drug name is very short - please verify spelling")
        
        return ValidationResult(
            is_valid=True,
            warnings=warnings,
        )
    
    def sanitize_query(self, query: str) -> str:
        """
        Sanitize a user query by removing potentially harmful content.
        
        Args:
            query: Query string to sanitize.
            
        Returns:
            Sanitized query string.
        """
        if not query:
            return ""
        
        # Remove HTML tags
        query = re.sub(r"<[^>]+>", "", query)
        
        # Remove script tags and content
        query = re.sub(r"<script[^>]*>.*?</script>", "", query, flags=re.IGNORECASE | re.DOTALL)
        
        # Remove javascript: protocol
        query = re.sub(r"javascript:", "", query, flags=re.IGNORECASE)
        
        # Remove event handlers
        query = re.sub(r"on\w+\s*=", "", query, flags=re.IGNORECASE)
        
        # Trim whitespace
        query = query.strip()
        
        # Limit length
        if len(query) > self.max_query_length:
            query = query[:self.max_query_length]
            logger.warning(f"Query truncated to {self.max_query_length} characters")
        
        return query
    
    def validate_explanation(self, explanation: DDIExplanation) -> ValidationResult:
        """
        Validate an LLM-generated explanation for safety and completeness.
        
        Args:
            explanation: DDIExplanation object to validate.
            
        Returns:
            ValidationResult.
        """
        errors = []
        warnings = []
        
        # Check if explanation is empty
        if not explanation.explanation_text or len(explanation.explanation_text.strip()) == 0:
            errors.append("Explanation text is empty")
        
        # Check for required fields (at least some content)
        if explanation.interaction_type == "Unknown" and explanation.severity == "Unknown":
            warnings.append("Both interaction type and severity are unknown - data may be incomplete")
        
        # Check if explanation contains disclaimer (if required)
        if self.require_disclaimer:
            if "disclaimer" not in explanation.explanation_text.lower():
                warnings.append("Explanation may be missing medical disclaimer")
        
        # Check for potentially harmful content in explanation
        harmful_keywords = [
            "guarantee",
            "cure",
            "definitely safe",
            "no side effects",
            "100% effective",
        ]
        
        explanation_lower = explanation.explanation_text.lower()
        for keyword in harmful_keywords:
            if keyword in explanation_lower:
                warnings.append(f"Explanation contains potentially misleading language: '{keyword}'")
        
        # Check source traceability
        if explanation.source_trace.get("num_sources", 0) == 0:
            warnings.append("Explanation has no source trace - may not be grounded")
        
        is_valid = len(errors) == 0
        
        return ValidationResult(
            is_valid=is_valid,
            error_message="; ".join(errors) if errors else None,
            warnings=warnings,
        )
    
    def add_safety_disclaimer(self, text: str) -> str:
        """
        Add medical disclaimer to text if not already present.
        
        Args:
            text: Text to add disclaimer to.
            
        Returns:
            Text with disclaimer appended.
        """
        if not self.require_disclaimer:
            return text
        
        # Check if disclaimer already present
        if "disclaimer" in text.lower() and "not a substitute" in text.lower():
            return text
        
        # Add disclaimer
        return text + "\n\n" + MEDICAL_DISCLAIMER
    
    def check_data_availability(
        self,
        retrieved_chunks: List,
        min_chunks: int = 1,
    ) -> ValidationResult:
        """
        Check if sufficient data is available for generating an explanation.
        
        Args:
            retrieved_chunks: List of retrieved chunks.
            min_chunks: Minimum number of chunks required.
            
        Returns:
            ValidationResult indicating if sufficient data is available.
        """
        if not retrieved_chunks:
            return ValidationResult(
                is_valid=False,
                error_message=f"No data available. Need at least {min_chunks} chunk(s).",
            )
        
        if len(retrieved_chunks) < min_chunks:
            return ValidationResult(
                is_valid=False,
                error_message=f"Insufficient data. Found {len(retrieved_chunks)} chunk(s), need at least {min_chunks}.",
            )
        
        return ValidationResult(is_valid=True)
    
    def handle_missing_data(
        self,
        query: str,
        retrieved_chunks: List,
        drug1: Optional[str] = None,
        drug2: Optional[str] = None,
    ) -> DDIExplanation:
        """
        Generate a fail-safe explanation when data is missing.
        
        Args:
            query: User query.
            retrieved_chunks: List of retrieved chunks (may be empty).
            drug1: First drug name.
            drug2: Second drug name.
            
        Returns:
            Safe DDIExplanation indicating data is missing.
        """
        logger.warning(f"No data available for query: {query[:50]}...")
        
        explanation_text = (
            f"I don't have information about this in my knowledge base.\n\n"
            f"Query: {query}\n\n"
            f"Please consult a qualified healthcare provider or pharmacist for information "
            f"about this drug interaction. This system only provides information based on "
            f"available data sources, which may not be complete.\n\n"
            f"{MEDICAL_DISCLAIMER}"
        )
        
        # Populate drugs if provided
        drugs = [drug1, drug2] if drug1 and drug2 else None
        
        return DDIExplanation(
            interaction_type="Unknown",
            severity="Unknown",
            mechanism="Information not available in source data.",
            clinical_effect="Information not available in source data.",
            recommendation="Please consult a qualified healthcare provider.",
            estimated_duration="Information not available in source data.",
            explanation_text=explanation_text,
            source_trace={"num_sources": 0, "sources": []},
            drugs=drugs
        )


# Convenience functions
def validate_drug_names(drug1: str, drug2: str) -> Tuple[bool, Optional[str]]:
    """
    Validate two drug names.
    
    Args:
        drug1: First drug name.
        drug2: Second drug name.
        
    Returns:
        Tuple of (is_valid, error_message).
    """
    guardrails = SafetyGuardrails()
    result = guardrails.validate_input(drug1=drug1, drug2=drug2)
    return result.is_valid, result.error_message


def sanitize_query(query: str) -> str:
    """
    Sanitize a user query.
    
    Args:
        query: Query string to sanitize.
        
    Returns:
        Sanitized query string.
    """
    guardrails = SafetyGuardrails()
    return guardrails.sanitize_query(query)


def validate_explanation(explanation: DDIExplanation) -> Tuple[bool, List[str]]:
    """
    Validate an explanation.
    
    Args:
        explanation: DDIExplanation to validate.
        
    Returns:
        Tuple of (is_valid, warnings).
    """
    guardrails = SafetyGuardrails()
    result = guardrails.validate_explanation(explanation)
    return result.is_valid, result.warnings


def add_safety_disclaimer(text: str) -> str:
    """
    Add safety disclaimer to text.
    
    Args:
        text: Text to add disclaimer to.
        
    Returns:
        Text with disclaimer.
    """
    guardrails = SafetyGuardrails()
    return guardrails.add_safety_disclaimer(text)


def check_data_availability(retrieved_chunks: List, min_chunks: int = 1) -> bool:
    """
    Check if sufficient data is available.
    
    Args:
        retrieved_chunks: List of retrieved chunks.
        min_chunks: Minimum chunks required.
        
    Returns:
        True if sufficient data is available.
    """
    guardrails = SafetyGuardrails()
    result = guardrails.check_data_availability(retrieved_chunks, min_chunks)
    return result.is_valid
