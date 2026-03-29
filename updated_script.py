import pandas as pd
import joblib
import re
import warnings
from datetime import datetime
import numpy as np

warnings.filterwarnings('ignore')

# --- Configuration ---
# Pointing to the NEW model you just trained
MODEL_DATA_FILE = 'gene_classifier_model_improved.joblib' 
EXPERT_RULES_FILE = 'expert_rules.csv'
DISEASE_DATABASE_FILE = 'disease_gene.xlsx'

def load_assets():
    """Loads all necessary models, scalers, and databases."""
    try:
        model_dict = joblib.load(MODEL_DATA_FILE)
        expert_rules_df = pd.read_csv(EXPERT_RULES_FILE)
        disease_db_df = pd.read_excel(DISEASE_DATABASE_FILE)
        
        # Standardize column names for predictable access
        disease_db_df.columns = ['Responsible Genes', 'Count', 'Types Cancer/ Disease Name']
        
        print(f"✅ ML Model loaded successfully: {model_dict['model_type']} (Accuracy: {model_dict['test_accuracy']:.1%})")
        print(f"✅ Expert rules loaded: {len(expert_rules_df)} rules")
        print(f"✅ Disease database loaded: {len(disease_db_df)} gene entries")
        
        return model_dict, expert_rules_df, disease_db_df
    except FileNotFoundError as e:
        print(f"❌ FATAL ERROR: A required file is missing: {e}")
        exit()

def calculate_features_from_sequence(dna_sequence, feature_columns, motifs):
    """Calculates all ML features dynamically from the raw DNA string."""
    dna_sequence = dna_sequence.upper().replace('U', 'T')
    seq_len = len(dna_sequence)
    
    # Initialize all required features with 0
    features = {col: 0 for col in feature_columns}
    
    # Basic sequence properties
    features['length'] = seq_len
    if seq_len > 0:
        features['gc_content'] = (dna_sequence.count('G') + dna_sequence.count('C')) / seq_len * 100
    
    # Extract Motif Features (Counts, Densities, and Max Runs)
    for motif in motifs:
        # 1. Total count
        count = len(re.findall(motif, dna_sequence))
        if f'{motif}_count' in features:
            features[f'{motif}_count'] = count
            
        # 2. Density
        if f'{motif}_density_per_kb' in features and seq_len > 0:
            features[f'{motif}_density_per_kb'] = (count / seq_len) * 1000
            
        # 3. Maximum Consecutive Run (The key ML feature)
        max_run = 0
        regex_pattern = f'({re.escape(motif)})+'
        for match in re.finditer(regex_pattern, dna_sequence):
            run_count = len(match.group(0)) // len(motif)
            if run_count > max_run:
                max_run = run_count
                
        if f'{motif}_max_consecutive_run' in features:
            features[f'{motif}_max_consecutive_run'] = max_run
    
    # Engineered Ratios
    if 'CAG_to_CTG_ratio' in features:
        features['CAG_to_CTG_ratio'] = features.get('CAG_count', 0) / (features.get('CTG_count', 0) + 1)
    if 'CGG_to_GAA_ratio' in features:
        features['CGG_to_GAA_ratio'] = features.get('CGG_count', 0) / (features.get('GAA_count', 0) + 1)
    
    # Aggregate stats
    repeat_count_cols = [f'{m}_count' for m in motifs if f'{m}_count' in features]
    if 'total_repeats' in features:
        features['total_repeats'] = sum(features.get(col, 0) for col in repeat_count_cols)
    if 'max_repeat_count' in features:
        features['max_repeat_count'] = max([features.get(col, 0) for col in repeat_count_cols] + [0])
    if 'repeat_diversity' in features:
        features['repeat_diversity'] = sum(1 for col in repeat_count_cols if features.get(col, 0) > 0)
    
    # Normalization
    for col in repeat_count_cols:
        norm_col = f'{col}_normalized'
        if norm_col in features:
            features[norm_col] = features.get(col, 0) / (seq_len + 1)
    
    # GC Categories
    if 'gc_high' in features:
        features['gc_high'] = 1 if features.get('gc_content', 0) > 50 else 0
    if 'gc_very_high' in features:
        features['gc_very_high'] = 1 if features.get('gc_content', 0) > 60 else 0
    
    # Return as DataFrame ensuring exact column order expected by the model
    return pd.DataFrame([features])[feature_columns]

def run_ml_prediction(dna_sequence, model_dict, motifs):
    """Runs the DNA sequence through the trained Machine Learning pipeline."""
    model = model_dict['model']
    scaler = model_dict['scaler']
    feature_columns = model_dict['feature_columns']
    
    # 1. Extract Features
    features_df = calculate_features_from_sequence(dna_sequence, feature_columns, motifs)
    
    # 2. Scale Features (Crucial step: must use the scaler fitted during training)
    scaled_features = scaler.transform(features_df)
    
    # 3. Predict
    prediction = model.predict(scaled_features)[0]
    probability = model.predict_proba(scaled_features)[0][1]
    
    return prediction, probability

def run_expert_scan(dna_sequence, rules_df):
    """Run standard medical rule-based analysis (for verification)."""
    pathogenic_hits = []
    for index, rule in rules_df.iterrows():
        motif = rule['Motif']
        threshold = rule['Danger_Threshold']
        
        max_run = 0
        regex_pattern = f'({re.escape(motif)})+'
        for match in re.finditer(regex_pattern, dna_sequence):
            run_count = len(match.group(0)) // len(motif)
            if run_count > max_run:
                max_run = run_count
        
        if max_run >= threshold:
            hit = rule.copy()
            hit['found_length'] = max_run
            pathogenic_hits.append(hit)
            
    return sorted(pathogenic_hits, key=lambda x: x['found_length'], reverse=True)

def analyze_dna(test_name, dna_sequence, model_dict, expert_rules_df):
    """Main analysis pipeline combining ML and Expert systems."""
    print("\n" + "="*70)
    print(f"🧪 {test_name}")
    print("="*70)
    
    motifs = expert_rules_df['Motif'].unique().tolist()
    
    # --- 1. Machine Learning Prediction ---
    print("🤖 [PHASE 1] MACHINE LEARNING PREDICTION")
    ml_prediction, ml_prob = run_ml_prediction(dna_sequence, model_dict, motifs)
    
    if ml_prediction == 1:
        print(f"   🚨 ML Output: HIGH RISK PATHOGENIC GENE DETECTED")
        print(f"   📊 AI Confidence: {ml_prob:.1%} certainty of disease-causing repetition.")
    else:
        print(f"   ✅ ML Output: NORMAL GENE")
        print(f"   📊 AI Confidence: {(1 - ml_prob):.1%} certainty of normal sequence.")

    # --- 2. Expert Rule Verification ---
    print("\n🔬 [PHASE 2] CLINICAL RULE-BASED VERIFICATION")
    expert_hits = run_expert_scan(dna_sequence, expert_rules_df)
    
    if expert_hits:
        for hit in expert_hits[:2]:
            print(f"   ⚠️ Medical Rule Triggered: {hit['Gene_Name']} associated with {hit['Disease_Name']}")
            print(f"      - Motif: {hit['Motif']} | Found: {hit['found_length']} | Clinical Threshold: {hit['Danger_Threshold']}")
    else:
        print("   ✅ Medical Rule Check: All motif run lengths are below known pathogenic thresholds.")
        
    # --- Conclusion ---
    print("\n📝 CONCLUSION:")
    if ml_prediction == 1 and len(expert_hits) > 0:
        print("   Model accurately learned clinical thresholds. ML and Medical Rules ALIGN.")
    elif ml_prediction == 0 and len(expert_hits) == 0:
        print("   Model correctly identified safe sequence. ML and Medical Rules ALIGN.")
    else:
        print("   ⚠️ ML and Medical Rules diverge. (Requires further review)")

# --- Testing Execution ---
if __name__ == "__main__":
    print("🚀 Initializing ML-Driven DNA Profiler...")
    model_dict, expert_rules_df, disease_db_df = load_assets()
    
    # --- CLINICAL TEST CASES ---
    
    # TEST 1: Healthy Gene (Normal CAG repetition, below threshold of ~35)
    healthy_dna = "AGCTTG" + ("CAG" * 15) + "TTACGCAT" * 10
    analyze_dna("TEST 1: Healthy Patient (15 CAG repeats)", healthy_dna, model_dict, expert_rules_df)
    
    # TEST 2: Huntington's Disease (Pathogenic CAG expansion, above threshold of ~40)
    hd_dna = "AGCTTG" + ("CAG" * 48) + "TTACGCAT" * 10
    analyze_dna("TEST 2: Pathogenic Expansion (48 CAG repeats - Huntington's)", hd_dna, model_dict, expert_rules_df)

    # TEST 3: Friedreich's Ataxia (Pathogenic GAA expansion)
    # The ML model must recognize a completely different motif's threshold
    frda_dna = "CCGATA" + ("GAA" * 100) + "GCCG" * 5
    analyze_dna("TEST 3: Pathogenic Expansion (100 GAA repeats - Friedreich's Ataxia)", frda_dna, model_dict, expert_rules_df)
    
    # TEST 4: High volume, but NO long chains (Testing if the ML learned the difference)
    # 50 CAGs scattered around, but no continuous chain longer than 5.
    scattered_dna = ("CAG" * 5 + "TTA" * 5) * 10
    analyze_dna("TEST 4: Scattered Repeats (High volume, short chains - Should be safe)", scattered_dna, model_dict, expert_rules_df)
    
    print("\n" + "="*70)
    print("🏁 ANALYSIS PIPELINE COMPLETE")
    print("="*70)