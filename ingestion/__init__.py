"""Data ingestion module for loading and processing DDI datasets."""

from ingestion.data_model import DrugInteraction
from ingestion.load_data import load_ddi_dataset

__all__ = ["DrugInteraction", "load_ddi_dataset"]

