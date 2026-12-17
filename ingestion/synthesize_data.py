
import pandas as pd
from pathlib import Path

def generate_synthesized_data():
    interactions = [
        # Cardiovascular
        {
            "drug1_name": "SILDENAFIL",
            "drug2_name": "NITROGLYCERIN",
            "interaction_type": "pharmacodynamic",
            "severity": "major",
            "mechanism": "Synergistic hypotensive effect",
            "clinical_effect": "Severe hypotension and myocardial infarction",
            "recommendation": "Contraindicated. Do not use together.",
            "evidence_level": "established"
        },
        {
            "drug1_name": "AMIODARONE",
            "drug2_name": "WARFARIN",
            "interaction_type": "pharmacokinetic",
            "severity": "major",
            "mechanism": "Amiodarone inhibits CYP2C9, increasing warfarin levels",
            "clinical_effect": "Increased risk of bleeding",
            "recommendation": "Reduce warfarin dose by 30-50% and monitor INR widely.",
            "evidence_level": "established"
        },
        {
            "drug1_name": "CLOPIDOGREL",
            "drug2_name": "OMEPRAZOLE",
            "interaction_type": "pharmacokinetic",
            "severity": "moderate",
            "mechanism": "Omeprazole inhibits CYP2C19 activation of clopidogrel",
            "clinical_effect": "Reduced antiplatelet effect, increased risk of clotting",
            "recommendation": "Avoid concurrent use; consider pantoprazole instead.",
            "evidence_level": "probable"
        },
        {
            "drug1_name": "SPIRONOLACTONE",
            "drug2_name": "POTASSIUM_CHLORIDE",
            "interaction_type": "pharmacodynamic",
            "severity": "major",
            "mechanism": "Additive potassium-sparing effects",
            "clinical_effect": "Severe hyperkalemia, arrhythmia",
            "recommendation": "Avoid routine use unless hypokalemia persists; monitor K+ closely.",
            "evidence_level": "established"
        },
        
        # Psychiatric / Neurology
        {
            "drug1_name": "FLUOXETINE",
            "drug2_name": "PHENELZINE",
            "interaction_type": "pharmacodynamic",
            "severity": "major",
            "mechanism": "Additive serotonergic effects (SSRI + MAOI)",
            "clinical_effect": "Serotonin syndrome (fatal)",
            "recommendation": "Contraindicated. Washout period required.",
            "evidence_level": "established"
        },
        {
            "drug1_name": "LITHIUM",
            "drug2_name": "IBUPROFEN",
            "interaction_type": "pharmacokinetic",
            "severity": "moderate",
            "mechanism": "NSAIDS reduce renal clearance of lithium",
            "clinical_effect": "Lithium toxicity (tremors, confusion)",
            "recommendation": "Monitor lithium levels; avoid NSAIDs if possible.",
            "evidence_level": "established"
        },
        {
            "drug1_name": "CARBAMAZEPINE",
            "drug2_name": "ERYTHROMYCIN",
            "interaction_type": "pharmacokinetic",
            "severity": "major",
            "mechanism": "Erythromycin inhibits CYP3A4 metabolism of carbamazepine",
            "clinical_effect": "Carbamazepine toxicity (dizziness, ataxia)",
            "recommendation": "Avoid combination or reduce carbamazepine dose.",
            "evidence_level": "established"
        },
        
        # Infectious Disease
        {
            "drug1_name": "CIPROFLOXACIN",
            "drug2_name": "THEOPHYLLINE",
            "interaction_type": "pharmacokinetic",
            "severity": "moderate",
            "mechanism": "Ciprofloxacin inhibits CYP1A2 metabolism of theophylline",
            "clinical_effect": "Theophylline toxicity (seizures, nausea)",
            "recommendation": "Monitor theophylline levels and reduce dose.",
            "evidence_level": "probable"
        },
        {
            "drug1_name": "RIFAMPIN",
            "drug2_name": "ORAL_CONTRACEPTIVES",
            "interaction_type": "pharmacokinetic",
            "severity": "major",
            "mechanism": "Rifampin induces CYP3A4, increasing metabolism of estrogens",
            "clinical_effect": "Contraceptive failure",
            "recommendation": "Use non-hormonal contraception.",
            "evidence_level": "established"
        },
        {
            "drug1_name": "TRIMETHOPRIM",
            "drug2_name": "METHOTREXATE",
            "interaction_type": "pharmacodynamic",
            "severity": "major",
            "mechanism": "Additive antifolate effects",
            "clinical_effect": "Bone marrow suppression, pancytopenia",
            "recommendation": "Avoid concurrent use.",
            "evidence_level": "established"
        },

        # Others
        {
            "drug1_name": "ALLOPURINOL",
            "drug2_name": "AZATHIOPRINE",
            "interaction_type": "pharmacokinetic",
            "severity": "major",
            "mechanism": "Allopurinol inhibits xanthine oxidase metabolism of azathioprine",
            "clinical_effect": "Severe bone marrow toxicity",
            "recommendation": "Reduce azathioprine dose by 75% if used together.",
            "evidence_level": "established"
        },
        {
            "drug1_name": "WARFARIN",
            "drug2_name": "GINKGO_BILOBA",
            "interaction_type": "pharmacodynamic",
            "severity": "moderate",
            "mechanism": "Additive antiplatelet effects",
            "clinical_effect": "Increased bleeding risk",
            "recommendation": "Avoid ginkgo in patients on warfarin.",
            "evidence_level": "possible"
        },
        {
            "drug1_name": "SIMVASTATIN",
            "drug2_name": "GRAPEFRUIT_JUICE",
            "interaction_type": "pharmacokinetic",
            "severity": "moderate",
            "mechanism": "Grapefruit juice inhibits intestinal CYP3A4",
            "clinical_effect": "Myopathy, rhabdomyolysis",
            "recommendation": "Avoid large quantities of grapefruit juice.",
            "evidence_level": "probable"
        }
    ]

    # Expand the dataset with more variations/synonyms if needed, 
    # but for now we essentially double it by adding the reverse pairs
    # to ensure bidirectional lookup works if the system is not smart enough yet.
    
    final_data = []
    for item in interactions:
        # Add original
        item['source'] = 'synthesized_kb'
        item['source_id'] = f"syn_{len(final_data)}"
        final_data.append(item)
        
        # Add reverse pair
        reverse_item = item.copy()
        reverse_item['drug1_name'] = item['drug2_name']
        reverse_item['drug2_name'] = item['drug1_name']
        reverse_item['source_id'] = f"syn_{len(final_data)}"
        final_data.append(reverse_item)

    df = pd.DataFrame(final_data)
    
    # Save
    output_path = Path(__file__).parent.parent / "data" / "raw" / "synthesized_ddi.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"✅ Synthesized {len(final_data)} interactions to {output_path}")

if __name__ == "__main__":
    generate_synthesized_data()
