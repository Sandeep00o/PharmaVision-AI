"""
PharmaVision-AI Knowledge Graph Visualization (50 Drugs)
Generates a professional, publication-ready knowledge graph image
showing drug-drug interactions for 50 key drugs across multiple therapeutic areas.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np
from pathlib import Path

# ============================================================================
# DRUG INTERACTION DATA (sourced from project datasets)
# ============================================================================

# 50 drugs spanning 9 therapeutic categories
DRUGS = {
    # ── Cardiovascular (12) ──
    "Warfarin":       {"class": "Anticoagulant",         "group": "cardiovascular"},
    "Amiodarone":     {"class": "Antiarrhythmic",        "group": "cardiovascular"},
    "Digoxin":        {"class": "Cardiac Glycoside",     "group": "cardiovascular"},
    "Clopidogrel":    {"class": "Antiplatelet (P2Y12)",  "group": "cardiovascular"},
    "Simvastatin":    {"class": "Statin",                "group": "cardiovascular"},
    "Lisinopril":     {"class": "ACE Inhibitor",         "group": "cardiovascular"},
    "Spironolactone": {"class": "K+-sparing Diuretic",   "group": "cardiovascular"},
    "Sildenafil":     {"class": "PDE5 Inhibitor",        "group": "cardiovascular"},
    "Amlodipine":     {"class": "Ca²⁺ Channel Blocker",  "group": "cardiovascular"},
    "Diltiazem":      {"class": "Ca²⁺ Channel Blocker",  "group": "cardiovascular"},
    "Losartan":       {"class": "ARB",                   "group": "cardiovascular"},
    "Rivaroxaban":    {"class": "Factor Xa Inhibitor",   "group": "cardiovascular"},
    "Furosemide":     {"class": "Loop Diuretic",          "group": "cardiovascular"},
    # ── CNS / Psychiatric (10) ──
    "Fluoxetine":     {"class": "SSRI Antidepressant",   "group": "cns"},
    "Phenelzine":     {"class": "MAOI Antidepressant",   "group": "cns"},
    "Lithium":        {"class": "Mood Stabilizer",       "group": "cns"},
    "Carbamazepine":  {"class": "Anticonvulsant",        "group": "cns"},
    "Phenytoin":      {"class": "Anticonvulsant",        "group": "cns"},
    "Tramadol":       {"class": "Opioid Analgesic",      "group": "cns"},
    "Sertraline":     {"class": "SSRI Antidepressant",   "group": "cns"},
    "Diazepam":       {"class": "Benzodiazepine",        "group": "cns"},
    "Quetiapine":     {"class": "Atypical Antipsychotic", "group": "cns"},
    "Haloperidol":    {"class": "Typical Antipsychotic",  "group": "cns"},
    "Venlafaxine":   {"class": "SNRI Antidepressant",    "group": "cns"},
    # ── Anti-infective (7) ──
    "Clarithromycin": {"class": "Macrolide Antibiotic",  "group": "antiinfective"},
    "Ciprofloxacin":  {"class": "Fluoroquinolone",       "group": "antiinfective"},
    "Erythromycin":   {"class": "Macrolide Antibiotic",  "group": "antiinfective"},
    "Rifampin":       {"class": "Rifamycin Antibiotic",  "group": "antiinfective"},
    "Fluconazole":    {"class": "Azole Antifungal",      "group": "antiinfective"},
    "Ketoconazole":   {"class": "Azole Antifungal",      "group": "antiinfective"},
    "Metronidazole":  {"class": "Nitroimidazole",        "group": "antiinfective"},
    # ── Metabolic / Endocrine (5) ──
    "Metformin":      {"class": "Biguanide (Diabetes)",  "group": "metabolic"},
    "Allopurinol":    {"class": "Xanthine Oxidase Inh.", "group": "metabolic"},
    "Levothyroxine":  {"class": "Thyroid Hormone",       "group": "metabolic"},
    "Glipizide":      {"class": "Sulfonylurea",          "group": "metabolic"},
    "Pioglitazone":   {"class": "Thiazolidinedione",     "group": "metabolic"},
    # ── GI / Respiratory (4) ──
    "Omeprazole":     {"class": "Proton Pump Inhibitor", "group": "gi"},
    "Theophylline":   {"class": "Bronchodilator",        "group": "gi"},
    "Pantoprazole":   {"class": "Proton Pump Inhibitor", "group": "gi"},
    "Montelukast":    {"class": "Leukotriene Antagonist", "group": "gi"},
    # ── Immunosuppressant (3) ──
    "Methotrexate":   {"class": "Antimetabolite",        "group": "immuno"},
    "Cyclosporine":   {"class": "Calcineurin Inhibitor", "group": "immuno"},
    "Tacrolimus":     {"class": "Calcineurin Inhibitor", "group": "immuno"},
    # ── Pain / Anti-inflammatory (5) ──
    "Aspirin":        {"class": "NSAID / Antiplatelet",  "group": "pain"},
    "Ibuprofen":      {"class": "NSAID",                 "group": "pain"},
    "Naproxen":       {"class": "NSAID",                 "group": "pain"},
    "Acetaminophen":  {"class": "Analgesic",             "group": "pain"},
    "Codeine":        {"class": "Opioid Analgesic",      "group": "pain"},
    # ── Corticosteroid (2) ──
    "Prednisone":     {"class": "Glucocorticoid",        "group": "cortico"},
    "Dexamethasone":  {"class": "Glucocorticoid",        "group": "cortico"},
}

# Interactions sourced from synthesized_ddi.csv + sample_ddi_dataset.csv
INTERACTIONS = [
    # ── Warfarin hub ──
    {"d1": "Warfarin", "d2": "Aspirin",       "type": "PD", "sev": "Major",    "eff": "Hemorrhage risk"},
    {"d1": "Warfarin", "d2": "Amiodarone",    "type": "PK", "sev": "Major",    "eff": "CYP2C9 → ↑ bleeding"},
    {"d1": "Warfarin", "d2": "Digoxin",       "type": "PK", "sev": "Moderate", "eff": "↑ Digoxin toxicity"},
    {"d1": "Warfarin", "d2": "Simvastatin",   "type": "PK", "sev": "Moderate", "eff": "CYP competition"},
    {"d1": "Warfarin", "d2": "Clopidogrel",   "type": "PD", "sev": "Major",    "eff": "Major bleeding"},
    {"d1": "Warfarin", "d2": "Fluconazole",   "type": "PK", "sev": "Major",    "eff": "CYP2C9 → ↑ INR"},
    {"d1": "Warfarin", "d2": "Metronidazole", "type": "PK", "sev": "Major",    "eff": "↑ Anticoag effect"},
    {"d1": "Warfarin", "d2": "Naproxen",      "type": "PD", "sev": "Major",    "eff": "GI bleeding risk"},
    # ── Cardiovascular cluster ──
    {"d1": "Simvastatin", "d2": "Amiodarone",    "type": "PK", "sev": "Major",    "eff": "Rhabdomyolysis"},
    {"d1": "Simvastatin", "d2": "Clarithromycin","type": "PK", "sev": "Major",    "eff": "CYP3A4 → myopathy"},
    {"d1": "Simvastatin", "d2": "Erythromycin",  "type": "PK", "sev": "Major",    "eff": "CYP3A4 inhibition"},
    {"d1": "Simvastatin", "d2": "Digoxin",       "type": "PK", "sev": "Moderate", "eff": "P-gp competition"},
    {"d1": "Simvastatin", "d2": "Diltiazem",     "type": "PK", "sev": "Major",    "eff": "↑ Statin levels"},
    {"d1": "Simvastatin", "d2": "Cyclosporine",  "type": "PK", "sev": "Major",    "eff": "Rhabdomyolysis risk"},
    {"d1": "Digoxin",  "d2": "Amiodarone",    "type": "PK", "sev": "Major",    "eff": "Fatal toxicity"},
    {"d1": "Clopidogrel", "d2": "Aspirin",    "type": "PD", "sev": "Moderate", "eff": "Dual antiplatelet"},
    {"d1": "Lisinopril","d2": "Spironolactone","type": "PD", "sev": "Major",    "eff": "Hyperkalemia"},
    {"d1": "Lisinopril","d2": "Losartan",      "type": "PD", "sev": "Major",    "eff": "Dual RAS blockade"},
    {"d1": "Sildenafil","d2": "Amiodarone",   "type": "PK", "sev": "Moderate", "eff": "QT prolongation"},
    {"d1": "Amlodipine","d2": "Simvastatin",  "type": "PK", "sev": "Moderate", "eff": "↑ Statin exposure"},
    {"d1": "Amlodipine","d2": "Cyclosporine", "type": "PK", "sev": "Moderate", "eff": "↑ CsA levels"},
    {"d1": "Diltiazem", "d2": "Digoxin",      "type": "PK", "sev": "Moderate", "eff": "↑ Digoxin level"},
    {"d1": "Diltiazem", "d2": "Carbamazepine","type": "PK", "sev": "Major",    "eff": "↑ CBZ toxicity"},
    {"d1": "Rivaroxaban","d2": "Aspirin",     "type": "PD", "sev": "Major",    "eff": "Bleeding risk"},
    {"d1": "Rivaroxaban","d2": "Ketoconazole","type": "PK", "sev": "Major",    "eff": "↑ Rivaroxaban lvl"},
    {"d1": "Losartan", "d2": "Spironolactone","type": "PD", "sev": "Major",    "eff": "Hyperkalemia"},
    # ── CNS cluster ──
    {"d1": "Fluoxetine","d2": "Phenelzine",    "type": "PD", "sev": "Major",    "eff": "Serotonin syndrome"},
    {"d1": "Fluoxetine","d2": "Tramadol",      "type": "PD", "sev": "Major",    "eff": "Serotonin risk"},
    {"d1": "Fluoxetine","d2": "Haloperidol",   "type": "PK", "sev": "Moderate", "eff": "CYP2D6 → ↑ HLP"},
    {"d1": "Lithium",  "d2": "Ibuprofen",     "type": "PK", "sev": "Moderate", "eff": "Li⁺ toxicity"},
    {"d1": "Lithium",  "d2": "Lisinopril",    "type": "PK", "sev": "Major",    "eff": "Li⁺ retention"},
    {"d1": "Lithium",  "d2": "Naproxen",      "type": "PK", "sev": "Major",    "eff": "↑ Li⁺ levels"},
    {"d1": "Carbamazepine","d2":"Erythromycin","type": "PK", "sev": "Major",    "eff": "CBZ toxicity"},
    {"d1": "Carbamazepine","d2":"Phenytoin",   "type": "PK", "sev": "Moderate", "eff": "Altered levels"},
    {"d1": "Carbamazepine","d2":"Quetiapine",  "type": "PK", "sev": "Major",    "eff": "↓ Quetiapine lvl"},
    {"d1": "Carbamazepine","d2":"Dexamethasone","type":"PK", "sev": "Moderate", "eff": "↓ Steroid effect"},
    {"d1": "Phenytoin", "d2": "Fluoxetine",   "type": "PK", "sev": "Moderate", "eff": "↑ Phenytoin levels"},
    {"d1": "Phenytoin", "d2": "Diazepam",     "type": "PK", "sev": "Moderate", "eff": "Altered metabolism"},
    {"d1": "Sertraline","d2": "Tramadol",      "type": "PD", "sev": "Major",    "eff": "Serotonin risk"},
    {"d1": "Sertraline","d2": "Phenelzine",    "type": "PD", "sev": "Major",    "eff": "Serotonin syndrome"},
    {"d1": "Diazepam",  "d2": "Codeine",      "type": "PD", "sev": "Major",    "eff": "CNS/resp depression"},
    {"d1": "Quetiapine","d2": "Haloperidol",   "type": "PD", "sev": "Moderate", "eff": "↑ QT prolongation"},
    {"d1": "Haloperidol","d2":"Lithium",       "type": "PD", "sev": "Major",    "eff": "Neuroleptic tox"},
    {"d1": "Tramadol", "d2": "Carbamazepine",  "type": "PK", "sev": "Moderate", "eff": "↓ Tramadol effect"},
    {"d1": "Venlafaxine","d2":"Tramadol",      "type": "PD", "sev": "Major",    "eff": "Serotonin syndrome"},
    {"d1": "Venlafaxine","d2":"Phenelzine",    "type": "PD", "sev": "Major",    "eff": "HTN crisis / serotonin"},
    {"d1": "Venlafaxine","d2":"Lithium",       "type": "PD", "sev": "Moderate", "eff": "Serotonin risk"},
    {"d1": "Furosemide","d2":"Digoxin",        "type": "PD", "sev": "Major",    "eff": "Hypokalemia → tox"},
    {"d1": "Furosemide","d2":"Lithium",        "type": "PK", "sev": "Major",    "eff": "↑ Li⁺ levels"},
    {"d1": "Furosemide","d2":"Lisinopril",     "type": "PD", "sev": "Moderate", "eff": "Hypotension"},
    # ── Anti-infective cluster ──
    {"d1": "Ciprofloxacin","d2":"Warfarin",    "type": "PK", "sev": "Moderate", "eff": "↑ INR / bleeding"},
    {"d1": "Ciprofloxacin","d2":"Phenytoin",   "type": "PK", "sev": "Moderate", "eff": "Altered seizure ctrl"},
    {"d1": "Ciprofloxacin","d2":"Cyclosporine","type": "PK", "sev": "Moderate", "eff": "↑ CsA nephrotox"},
    {"d1": "Clarithromycin","d2":"Carbamazepine","type":"PK","sev": "Major",    "eff": "CYP3A4 → toxicity"},
    {"d1": "Clarithromycin","d2":"Digoxin",    "type": "PK", "sev": "Major",    "eff": "P-gp → ↑ Dig levels"},
    {"d1": "Clarithromycin","d2":"Quetiapine", "type": "PK", "sev": "Major",    "eff": "↑ Quetiapine lvl"},
    {"d1": "Erythromycin","d2":"Digoxin",      "type": "PK", "sev": "Moderate", "eff": "↑ Digoxin exposure"},
    {"d1": "Rifampin",  "d2": "Warfarin",      "type": "PK", "sev": "Major",    "eff": "CYP induction → ↓ INR"},
    {"d1": "Rifampin",  "d2": "Simvastatin",   "type": "PK", "sev": "Major",    "eff": "CYP3A4 → ↓ statin"},
    {"d1": "Rifampin",  "d2": "Digoxin",       "type": "PK", "sev": "Moderate", "eff": "P-gp induction"},
    {"d1": "Rifampin",  "d2": "Theophylline",  "type": "PK", "sev": "Moderate", "eff": "↓ Theophylline lvl"},
    {"d1": "Rifampin",  "d2": "Tacrolimus",    "type": "PK", "sev": "Major",    "eff": "↓ Tacrolimus level"},
    {"d1": "Rifampin",  "d2": "Cyclosporine",  "type": "PK", "sev": "Major",    "eff": "↓ CsA → rejection"},
    {"d1": "Fluconazole","d2": "Phenytoin",    "type": "PK", "sev": "Major",    "eff": "↑ Phenytoin level"},
    {"d1": "Fluconazole","d2": "Glipizide",    "type": "PK", "sev": "Moderate", "eff": "↑ Hypoglycemia"},
    {"d1": "Fluconazole","d2": "Cyclosporine", "type": "PK", "sev": "Major",    "eff": "↑ CsA nephrotox"},
    {"d1": "Ketoconazole","d2":"Simvastatin",  "type": "PK", "sev": "Major",    "eff": "Rhabdomyolysis"},
    {"d1": "Ketoconazole","d2":"Tacrolimus",   "type": "PK", "sev": "Major",    "eff": "↑ Tacrolimus tox"},
    {"d1": "Ketoconazole","d2":"Sildenafil",   "type": "PK", "sev": "Moderate", "eff": "↑ PDE5 inhibitor"},
    {"d1": "Metronidazole","d2":"Lithium",     "type": "PK", "sev": "Moderate", "eff": "↑ Li⁺ toxicity"},
    # ── Pain cluster ──
    {"d1": "Ibuprofen","d2": "Aspirin",        "type": "PD", "sev": "Moderate", "eff": "GI bleeding risk"},
    {"d1": "Ibuprofen","d2": "Warfarin",       "type": "PD", "sev": "Major",    "eff": "↑ Bleeding"},
    {"d1": "Ibuprofen","d2": "Methotrexate",   "type": "PK", "sev": "Major",    "eff": "↓ MTX excretion"},
    {"d1": "Naproxen", "d2": "Lithium",        "type": "PK", "sev": "Major",    "eff": "↑ Li⁺ levels"},
    {"d1": "Naproxen", "d2": "Metformin",      "type": "PK", "sev": "Minor",    "eff": "↑ Renal risk"},
    {"d1": "Acetaminophen","d2":"Warfarin",    "type": "PK", "sev": "Moderate", "eff": "↑ INR at high dose"},
    {"d1": "Codeine",  "d2": "Fluoxetine",     "type": "PK", "sev": "Major",    "eff": "CYP2D6 → ↓ efficacy"},
    {"d1": "Codeine",  "d2": "Phenelzine",     "type": "PD", "sev": "Major",    "eff": "Serotonin/CNS risk"},
    # ── Metabolic cluster ──
    {"d1": "Metformin","d2": "Clopidogrel",    "type": "PK", "sev": "Minor",    "eff": "OCT transport"},
    {"d1": "Metformin","d2": "Digoxin",        "type": "PK", "sev": "Minor",    "eff": "Renal competition"},
    {"d1": "Levothyroxine","d2":"Omeprazole",  "type": "PK", "sev": "Moderate", "eff": "↓ T4 absorption"},
    {"d1": "Levothyroxine","d2":"Pantoprazole","type":"PK", "sev": "Moderate", "eff": "↓ T4 absorption"},
    {"d1": "Glipizide","d2": "Fluconazole",    "type": "PK", "sev": "Moderate", "eff": "↑ Hypoglycemia"},
    {"d1": "Pioglitazone","d2":"Glipizide",    "type": "PD", "sev": "Minor",    "eff": "Additive hypoG"},
    {"d1": "Pioglitazone","d2":"Rifampin",     "type": "PK", "sev": "Moderate", "eff": "↓ PGZ levels"},
    {"d1": "Aspirin",  "d2": "Spironolactone", "type": "PD", "sev": "Moderate", "eff": "↓ Diuretic effect"},
    # ── GI / Respiratory cluster ──
    {"d1": "Omeprazole","d2": "Clopidogrel",   "type": "PK", "sev": "Major",    "eff": "CYP2C19 → ↓ efficacy"},
    {"d1": "Omeprazole","d2": "Digoxin",       "type": "PK", "sev": "Moderate", "eff": "↑ Digoxin absorption"},
    {"d1": "Omeprazole","d2": "Phenytoin",     "type": "PK", "sev": "Moderate", "eff": "CYP2C19 competition"},
    {"d1": "Omeprazole","d2": "Methotrexate",  "type": "PK", "sev": "Major",    "eff": "↓ MTX clearance"},
    {"d1": "Pantoprazole","d2":"Methotrexate", "type": "PK", "sev": "Moderate", "eff": "↓ MTX excretion"},
    {"d1": "Theophylline","d2":"Ciprofloxacin","type": "PK", "sev": "Major",    "eff": "CYP1A2 → ↑ toxicity"},
    {"d1": "Theophylline","d2":"Erythromycin", "type": "PK", "sev": "Moderate", "eff": "↑ Theophylline lvl"},
    {"d1": "Theophylline","d2":"Carbamazepine","type": "PK", "sev": "Moderate", "eff": "↓ Both levels"},
    {"d1": "Montelukast","d2":"Theophylline",  "type": "PK", "sev": "Minor",    "eff": "Bronchodilator adj."},
    # ── Immunosuppressant cluster ──
    {"d1": "Methotrexate","d2":"Aspirin",      "type": "PK", "sev": "Major",    "eff": "Renal → ↑ MTX"},
    {"d1": "Methotrexate","d2":"Allopurinol",  "type": "PK", "sev": "Major",    "eff": "↑ MTX bone marrow tox"},
    {"d1": "Methotrexate","d2":"Prednisone",   "type": "PD", "sev": "Moderate", "eff": "Immunosupp synergy"},
    {"d1": "Cyclosporine","d2":"Tacrolimus",   "type": "PD", "sev": "Major",    "eff": "↑↑ Nephrotoxicity"},
    {"d1": "Cyclosporine","d2":"Digoxin",      "type": "PK", "sev": "Moderate", "eff": "↑ Digoxin level"},
    {"d1": "Cyclosporine","d2":"Prednisone",   "type": "PK", "sev": "Moderate", "eff": "↑ Both levels"},
    {"d1": "Tacrolimus","d2": "Ibuprofen",     "type": "PD", "sev": "Major",    "eff": "↑ Nephrotoxicity"},
    {"d1": "Tacrolimus","d2": "Erythromycin",  "type": "PK", "sev": "Major",    "eff": "↑ Tacrolimus level"},
    # ── Corticosteroid bridges ──
    {"d1": "Prednisone","d2": "Aspirin",       "type": "PD", "sev": "Moderate", "eff": "GI ulcer risk"},
    {"d1": "Prednisone","d2": "Warfarin",      "type": "PK", "sev": "Moderate", "eff": "Variable INR"},
    {"d1": "Dexamethasone","d2":"Phenytoin",   "type": "PK", "sev": "Moderate", "eff": "↓ Steroid efficacy"},
    {"d1": "Dexamethasone","d2":"Rifampin",    "type": "PK", "sev": "Major",    "eff": "CYP3A4 → ↓ Dexa"},
    {"d1": "Allopurinol","d2":"Warfarin",      "type": "PK", "sev": "Moderate", "eff": "↑ Warfarin effect"},
    {"d1": "Amiodarone","d2":"Phenytoin",      "type": "PK", "sev": "Moderate", "eff": "↑ Phenytoin levels"},
]

# ============================================================================
# COLOR PALETTE
# ============================================================================

BG_COLOR = "#080c1f"

GROUP_COLORS = {
    "cardiovascular": ("#4fc3f7", "#0277bd"),   # blue
    "cns":            ("#ce93d8", "#7b1fa2"),    # purple
    "antiinfective":  ("#ffb74d", "#e65100"),    # orange
    "metabolic":      ("#81c784", "#2e7d32"),    # green
    "pain":           ("#ef5350", "#b71c1c"),    # red
    "gi":             ("#ffd54f", "#f9a825"),    # amber
    "immuno":         ("#80deea", "#00838f"),    # teal
    "cortico":        ("#f48fb1", "#c2185b"),    # pink
}

GROUP_LABELS = {
    "cardiovascular": "Cardiovascular",
    "cns": "CNS / Psych",
    "antiinfective": "Anti-infective",
    "metabolic": "Metabolic",
    "pain": "Pain / NSAID",
    "gi": "GI / Respiratory",
    "immuno": "Immunosupp.",
    "cortico": "Corticosteroid",
}

SEVERITY_COLORS = {
    "Major":    "#ff1744",
    "Moderate": "#ffab00",
    "Minor":    "#69f0ae",
}

SEVERITY_WIDTHS = {
    "Major":    2.8,
    "Moderate": 1.8,
    "Minor":    1.0,
}


def create_knowledge_graph():
    """Generate the publication-ready knowledge graph with 50 drugs."""

    # Filter out interactions referencing drugs not in DRUGS
    valid_interactions = [i for i in INTERACTIONS
                         if i["d1"] in DRUGS and i["d2"] in DRUGS]

    fig = plt.figure(figsize=(34, 26), facecolor=BG_COLOR, dpi=150)
    ax = fig.add_axes([0.04, 0.07, 0.92, 0.80])
    ax.set_facecolor(BG_COLOR)
    ax.axis('off')

    # Build graph
    G = nx.Graph()
    for name, info in DRUGS.items():
        G.add_node(name, **info)
    for inter in valid_interactions:
        G.add_edge(inter["d1"], inter["d2"],
                   type=inter["type"], severity=inter["sev"], effect=inter["eff"])

    # Layout — Kamada-Kawai gives cleaner spread for denser graphs
    pos = nx.kamada_kawai_layout(G, scale=2.0)

    ax.set_xlim(-2.8, 2.8)
    ax.set_ylim(-2.5, 2.5)
    ax.set_aspect('equal')

    # ── EDGES ──────────────────────────────────────────────────────────────
    for (u, v, data) in G.edges(data=True):
        sev = data.get("severity", "Moderate")
        itype = data.get("type", "PK")
        color = SEVERITY_COLORS.get(sev, "#ffab00")
        width = SEVERITY_WIDTHS.get(sev, 1.8)

        x1, y1 = pos[u]
        x2, y2 = pos[v]

        # Glow layers
        ax.plot([x1, x2], [y1, y2], color=color, alpha=0.06,
                linewidth=width * 4, solid_capstyle='round', zorder=1)
        ax.plot([x1, x2], [y1, y2], color=color, alpha=0.14,
                linewidth=width * 2.2, solid_capstyle='round', zorder=2)

        # Edge line
        ls = '--' if itype == "PD" else '-'
        ax.plot([x1, x2], [y1, y2], color=color, alpha=0.80,
                linewidth=width, linestyle=ls,
                solid_capstyle='round', zorder=3)

        # Edge label
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        dx, dy = x2 - x1, y2 - y1
        length = max(np.sqrt(dx**2 + dy**2), 0.01)
        # perpendicular offset
        ox, oy = -dy / length * 0.05, dx / length * 0.05

        eff = data.get("effect", "")
        if eff:
            ax.text(mx + ox, my + oy, eff,
                    fontsize=4.5, color=color, alpha=0.75,
                    ha='center', va='center', fontweight='bold',
                    fontfamily='sans-serif',
                    bbox=dict(boxstyle='round,pad=0.10',
                              facecolor=BG_COLOR, edgecolor=color,
                              alpha=0.60, linewidth=0.3),
                    zorder=6)

    # ── NODES ──────────────────────────────────────────────────────────────
    node_radius = 0.09
    for node, (x, y) in pos.items():
        info = DRUGS[node]
        fg, glow = GROUP_COLORS[info["group"]]

        # Glow rings
        for r, a in [(0.15, 0.03), (0.12, 0.07), (0.10, 0.10)]:
            ax.add_patch(plt.Circle((x, y), r, facecolor=glow, alpha=a, zorder=4))

        # Main circle
        ax.add_patch(plt.Circle((x, y), node_radius, facecolor=fg, alpha=0.92,
                                linewidth=1.5, edgecolor='white', zorder=5))

        # Inner shine
        ax.add_patch(plt.Circle((x, y - 0.012), 0.055,
                                facecolor='white', alpha=0.13, zorder=5))

        # Node label — drug name
        display_name = node.upper()
        if len(display_name) <= 8:
            fs = 7
        elif len(display_name) <= 11:
            fs = 6
        else:
            fs = 5
        ax.text(x, y + 0.008, display_name,
                fontsize=fs, fontweight='bold', color='white',
                ha='center', va='center', zorder=7,
                fontfamily='sans-serif')

        # Drug class below node
        ax.text(x, y - 0.115, info["class"],
                fontsize=4.5, color=fg, alpha=0.85,
                ha='center', va='top', zorder=7,
                fontfamily='sans-serif', fontstyle='italic')

    # ── TITLE ──────────────────────────────────────────────────────────────
    n_interactions = len(valid_interactions)
    n_drugs = len(DRUGS)
    n_categories = len(GROUP_LABELS)

    fig.text(0.50, 0.945,
             "PharmaVision-AI  ·  Drug-Drug Interaction Knowledge Graph",
             fontsize=30, fontweight='bold', color='white',
             ha='center', va='center', fontfamily='sans-serif')
    fig.text(0.50, 0.918,
             f"Graph-RAG Architecture  |  {n_drugs} Drugs  ·  {n_interactions} Interactions  |  "
             f"{n_categories} Therapeutic Categories  |  Pharmacokinetic & Pharmacodynamic Pathways",
             fontsize=12, color='#90caf9', alpha=0.85,
             ha='center', va='center', fontfamily='sans-serif')

    # ── LEGEND (bottom) ───────────────────────────────────────────────────
    ly = 0.050
    lx = 0.06

    # Severity
    fig.text(lx, ly + 0.015, "SEVERITY:", fontsize=9, fontweight='bold',
             color='#b0bec5', fontfamily='sans-serif')
    sev_items = [("Major", SEVERITY_COLORS["Major"]),
                 ("Moderate", SEVERITY_COLORS["Moderate"]),
                 ("Minor", SEVERITY_COLORS["Minor"])]
    for i, (label, c) in enumerate(sev_items):
        xi = lx + 0.08 + i * 0.10
        line = Line2D([xi, xi + 0.025], [ly + 0.015, ly + 0.015],
                      color=c, linewidth=4, solid_capstyle='round',
                      transform=fig.transFigure)
        fig.add_artist(line)
        fig.text(xi + 0.03, ly + 0.015, label,
                 fontsize=8, color=c, va='center', fontfamily='sans-serif')

    # Edge type
    ey = ly - 0.01
    fig.text(lx, ey, "EDGE TYPE:", fontsize=9, fontweight='bold',
             color='#b0bec5', fontfamily='sans-serif')
    l1 = Line2D([lx + 0.08, lx + 0.105], [ey, ey],
                color='#90caf9', linewidth=2.5, transform=fig.transFigure)
    fig.add_artist(l1)
    fig.text(lx + 0.11, ey, "PK (Pharmacokinetic)", fontsize=8,
             color='#90caf9', va='center', fontfamily='sans-serif')
    l2 = Line2D([lx + 0.24, lx + 0.265], [ey, ey],
                color='#90caf9', linewidth=2.5, linestyle='--',
                transform=fig.transFigure)
    fig.add_artist(l2)
    fig.text(lx + 0.27, ey, "PD (Pharmacodynamic)", fontsize=8,
             color='#90caf9', va='center', fontfamily='sans-serif')

    # Drug class (right side)
    cx = 0.52
    fig.text(cx, ly + 0.015, "DRUG CATEGORY:", fontsize=9, fontweight='bold',
             color='#b0bec5', fontfamily='sans-serif')
    for i, (grp, label) in enumerate(GROUP_LABELS.items()):
        fg, _ = GROUP_COLORS[grp]
        xi = cx + 0.12 + i * 0.065
        circ = plt.Circle((xi, ly + 0.015), 0.005, facecolor=fg,
                          transform=fig.transFigure, zorder=10)
        fig.add_artist(circ)
        fig.text(xi + 0.008, ly + 0.015, label,
                 fontsize=7, color=fg, va='center', fontfamily='sans-serif')

    # ── STATS BOX (top-left) ──────────────────────────────────────────────
    n_major = sum(1 for i in valid_interactions if i["sev"] == "Major")
    n_mod   = sum(1 for i in valid_interactions if i["sev"] == "Moderate")
    n_minor = sum(1 for i in valid_interactions if i["sev"] == "Minor")
    density = 2 * n_interactions / (n_drugs * (n_drugs - 1))

    stats = (
        f"Graph Statistics\n"
        f"{'━' * 24}\n"
        f"◉ Drug nodes:      {n_drugs}\n"
        f"◉ Interaction edges:{n_interactions}\n"
        f"◉ Major severity:  {n_major}\n"
        f"◉ Moderate:        {n_mod}\n"
        f"◉ Minor:           {n_minor}\n"
        f"◉ Graph density:   {density:.2f}"
    )
    fig.text(0.09, 0.88, stats, fontsize=8.5, color='#b0bec5',
             fontfamily='monospace', ha='center', va='top',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#111530',
                       edgecolor='#4fc3f7', alpha=0.85, linewidth=1.5),
             linespacing=1.5)

    # ── ARCHITECTURE BOX (top-right) ──────────────────────────────────────
    arch = (
        "Architecture Components\n"
        f"{'━' * 24}\n"
        "◉ Graph:  NetworkX / Neo4j\n"
        "◉ RAG:    Semantic Search\n"
        "◉ Embed:  Sentence-BERT\n"
        "◉ LLM:    Google Gemini\n"
        "◉ Data:   DDI Knowledge Base\n"
        "◉ Stack:  Next.js + FastAPI"
    )
    fig.text(0.91, 0.88, arch, fontsize=8.5, color='#b0bec5',
             fontfamily='monospace', ha='center', va='top',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#111530',
                       edgecolor='#4fc3f7', alpha=0.85, linewidth=1.5),
             linespacing=1.5)

    # ── SAVE ──────────────────────────────────────────────────────────────
    output_dir = Path(__file__).parent / "figures"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "knowledge_graph_visualization.png"
    fig.savefig(output_path, dpi=200, bbox_inches='tight',
                facecolor=BG_COLOR, edgecolor='none', pad_inches=0.3)
    plt.close(fig)

    print(f"\n✅ Knowledge Graph saved to: {output_path}")
    print(f"   Image size: {output_path.stat().st_size / 1024:.0f} KB")
    print(f"   Drugs: {n_drugs}  |  Interactions: {n_interactions}")
    return output_path


if __name__ == "__main__":
    print("=" * 60)
    print("  PharmaVision-AI Knowledge Graph Generator (50 Drugs)")
    print("=" * 60)
    output = create_knowledge_graph()
    print(f"\n🎉 Done! Open the image at:\n   {output}")
