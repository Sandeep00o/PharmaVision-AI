"""Helper utilities for data processing and validation."""

from pathlib import Path
from typing import Optional


def get_project_root() -> Path:
    """
    Get the project root directory.
    
    Returns:
        Path to the project root.
    """
    current_file = Path(__file__).resolve()
    # Go up from utils/ to project root
    return current_file.parent.parent


def ensure_dir_exists(path: Path) -> None:
    """
    Ensure a directory exists, creating it if necessary.
    
    Args:
        path: Directory path to ensure exists.
    """
    path.mkdir(parents=True, exist_ok=True)


def normalize_drug_name(name: str) -> str:
    """
    Normalize a drug name to a standard format.
    
    This helps with matching drugs across different datasets and user inputs.
    
    Args:
        name: Raw drug name string.
        
    Returns:
        Normalized drug name (uppercase, stripped, standardized spacing).
    """
    if not name:
        return ""
    
    # Convert to uppercase, strip whitespace, replace multiple spaces with single
    normalized = " ".join(name.upper().strip().split())
    return normalized

