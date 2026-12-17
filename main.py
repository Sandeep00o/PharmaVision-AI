#!/usr/bin/env python3
"""
PharmaVision AI - Main Entry Point

A production-grade Drug Intelligence Platform for Drug-Drug Interaction Detection.

Usage:
    python main.py interaction <drug1> <drug2>
    python main.py query "<query text>"
    python main.py stats
"""

from app.cli import cli

if __name__ == "__main__":
    cli()
