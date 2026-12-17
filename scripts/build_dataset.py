#!/usr/bin/env python3
"""
Build the combined cleaned DDI dataset from raw CSV sources.

Usage:
    python scripts/build_dataset.py
"""

import argparse
import logging
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from ingestion.load_data import load_ddi_dataset, save_cleaned_dataset
from ingestion.synthesize_data import generate_synthesized_data

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def build_combined_dataset(output_path: Path) -> int:
    """Load available raw datasets and write a canonical cleaned CSV."""
    raw_dir = project_root / "data" / "raw"
    sample_file = raw_dir / "sample_ddi_dataset.csv"
    synth_file = raw_dir / "synthesized_ddi.csv"
    mendeley_file = raw_dir / "mendeley_ddi.csv"

    if not synth_file.exists():
        logger.info("Synthesized dataset not found; generating...")
        generate_synthesized_data()

    all_interactions = []
    for path, source_name in [
        (sample_file, "sample_ddi_dataset"),
        (synth_file, "synthesized_ddi"),
        (mendeley_file, "mendeley_ddi"),
    ]:
        if path.exists():
            records = load_ddi_dataset(path, source_name=source_name)
            all_interactions.extend(records)
            logger.info("Loaded %d records from %s", len(records), path.name)
        else:
            logger.warning("Skipping missing raw dataset: %s", path)

    if not all_interactions:
        raise FileNotFoundError(f"No raw datasets found in {raw_dir}")

    save_cleaned_dataset(all_interactions, output_path)
    return len(all_interactions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build combined cleaned DDI CSV")
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "data" / "cleaned" / "combined_ddi_dataset.csv",
        help="Output CSV path",
    )
    args = parser.parse_args()
    count = build_combined_dataset(args.output)
    print(f"Saved {count} interactions to {args.output}")
