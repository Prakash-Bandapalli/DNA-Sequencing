import tkinter as tk
from tkinter import scrolledtext, font
import pandas as pd
import re
from datetime import datetime
import warnings
import joblib
import numpy as np

# Suppress minor warnings for a cleaner experience
warnings.filterwarnings('ignore')

# --- Configuration ---
MODEL_DATA_FILE = 'gene_classifier_model_improved.joblib'
EXPERT_RULES_FILE = 'expert_rules.csv'
DISEASE_DATABASE_FILE = 'disease_gene.xlsx'

# ==============================================================================
# 1. CORE ANALYSIS LOGIC
# ==============================================================================

def load_assets():
    """Loads the ML model, scalers, and databases into memory."""
    try:
        model_dict = joblib.load(MODEL_DATA_FILE)
        expert_rules_df = pd.read_csv(EXPERT_RULES_FILE)
        disease_db_df = pd.read_excel(DISEASE_DATABASE_FILE)
        # Standardize column names
        disease_db_df.columns = ['Responsible Genes', 'Count', 'Types Cancer/ Disease Name']
        return model_dict, expert_rules_df, disease_db_df
    except FileNotFoundError as e:
        return None, None, f"FATAL ERROR: A required file is missing: {e.filename}"

def calculate_features_from_sequence(dna_sequence, feature_columns, motifs):
    """Calculates all ML features dynamically from the raw DNA string."""
    dna_sequence = dna_sequence.upper().replace('U', 'T')
    seq_len = len(dna_sequence)
    features = {col: 0 for col in feature_columns}
    
    features['length'] = seq_len
    if seq_len > 0:
        features['gc_content'] = (dna_sequence.count('G') + dna_sequence.count('C')) / seq_len * 100
    
    for motif in motifs:
        count = len(re.findall(motif, dna_sequence))
        if f'{motif}_count' in features:
            features[f'{motif}_count'] = count
            
        if f'{motif}_density_per_kb' in features and seq_len > 0:
            features[f'{motif}_density_per_kb'] = (count / seq_len) * 1000
            
        max_run = 0
        regex_pattern = f'({re.escape(motif)})+'
        for match in re.finditer(regex_pattern, dna_sequence):
            run_count = len(match.group(0)) // len(motif)
            if run_count > max_run:
                max_run = run_count
                
        if f'{motif}_max_consecutive_run' in features:
            features[f'{motif}_max_consecutive_run'] = max_run
    
    if 'CAG_to_CTG_ratio' in features:
        features['CAG_to_CTG_ratio'] = features.get('CAG_count', 0) / (features.get('CTG_count', 0) + 1)
    if 'CGG_to_GAA_ratio' in features:
        features['CGG_to_GAA_ratio'] = features.get('CGG_count', 0) / (features.get('GAA_count', 0) + 1)
    
    repeat_count_cols = [f'{m}_count' for m in motifs if f'{m}_count' in features]
    if 'total_repeats' in features:
        features['total_repeats'] = sum(features.get(col, 0) for col in repeat_count_cols)
    if 'max_repeat_count' in features:
        features['max_repeat_count'] = max([features.get(col, 0) for col in repeat_count_cols] + [0])
    if 'repeat_diversity' in features:
        features['repeat_diversity'] = sum(1 for col in repeat_count_cols if features.get(col, 0) > 0)
    
    for col in repeat_count_cols:
        norm_col = f'{col}_normalized'
        if norm_col in features:
            features[norm_col] = features.get(col, 0) / (seq_len + 1)
    
    if 'gc_high' in features:
        features['gc_high'] = 1 if features.get('gc_content', 0) > 50 else 0
    if 'gc_very_high' in features:
        features['gc_very_high'] = 1 if features.get('gc_content', 0) > 60 else 0
    
    return pd.DataFrame([features])[feature_columns]

def run_ml_prediction(dna_sequence, model_dict, motifs):
    """Runs the DNA sequence through the trained XGBoost model."""
    model = model_dict['model']
    scaler = model_dict['scaler']
    feature_columns = model_dict['feature_columns']
    
    features_df = calculate_features_from_sequence(dna_sequence, feature_columns, motifs)
    scaled_features = scaler.transform(features_df)
    
    prediction = model.predict(scaled_features)[0]
    probability = model.predict_proba(scaled_features)[0][1]
    
    return prediction, probability

def run_expert_scan(dna_sequence, rules_df):
    """Run standard medical rule-based analysis."""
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

def generate_report(dna_sequence, model_dict, expert_rules_df, disease_db):
    """Generates the formatted UI report."""
    report = []
    seq_len = len(dna_sequence)
    motifs = expert_rules_df['Motif'].unique().tolist()
    
    # --- Phase 1: Machine Learning Prediction ---
    report.append(("🤖 [PHASE 1] MACHINE LEARNING PREDICTION\n", "header"))
    try:
        ml_prediction, ml_prob = run_ml_prediction(dna_sequence, model_dict, motifs)
        
        if ml_prediction == 1:
            report.append(("  🚨 HIGH RISK PATHOGENIC GENE DETECTED\n", "risk_high"))
            report.append((f"  📊 AI Confidence: {ml_prob:.1%} certainty of disease-causing repetition.\n", "normal"))
        else:
            report.append(("  ✅ NORMAL GENE\n", "risk_low"))
            report.append((f"  📊 AI Confidence: {(1 - ml_prob):.1%} certainty of normal sequence.\n", "normal"))
    except Exception as e:
        report.append((f"  Error in ML prediction: {str(e)}\n", "risk_high"))
        ml_prediction = -1

    # --- Phase 2: Expert Rule Verification ---
    report.append(("\n🔬 [PHASE 2] CLINICAL RULE-BASED VERIFICATION\n", "header"))
    expert_hits = run_expert_scan(dna_sequence, expert_rules_df)
    
    if expert_hits:
        for hit in expert_hits:
            report.append((f"  ⚠️ Medical Rule Triggered: {hit['Gene_Name']} ({hit['Disease_Name']})\n", "subheader"))
            report.append((f"     - Motif: {hit['Motif']} | Found Length: {hit['found_length']} | Clinical Threshold: {hit['Danger_Threshold']}\n", "normal"))
    else:
        report.append(("  ✅ Medical Rule Check: All motif run lengths are below known pathogenic thresholds.\n", "risk_low"))

    # --- Conclusion ---
    report.append(("\n📝 CONCLUSION:\n", "header"))
    if ml_prediction == 1 and len(expert_hits) > 0:
        report.append(("  Model accurately learned clinical thresholds. ML and Medical Rules ALIGN.\n", "risk_high"))
    elif ml_prediction == 0 and len(expert_hits) == 0:
        report.append(("  Model correctly identified safe sequence. ML and Medical Rules ALIGN.\n", "risk_low"))
    else:
        report.append(("  ⚠️ ML and Medical Rules diverge. (Requires further review)\n", "subheader"))

    # --- Additional Disease Context ---
    if expert_hits:
        report.append(("\n\n--- CLINICAL CONTEXT DATABASE ---\n", "header"))
        genes_checked = set()
        found_additional = False
        for hit in expert_hits:
            gene_name = hit['Gene_Name']
            if gene_name not in genes_checked:
                genes_checked.add(gene_name)
                linked_diseases = disease_db[disease_db['Responsible Genes'].str.contains(gene_name, case=False, na=False)]
                if not linked_diseases.empty:
                    found_additional = True
                    report.append((f"🧬 The gene '{gene_name}' is also associated with:\n", "subheader"))
                    for disease in linked_diseases['Types Cancer/ Disease Name'].head(3):
                        report.append((f"    - {str(disease)[:80]}\n", "normal"))
        if not found_additional:
             report.append(("No additional disease associations for the identified genes were found in the database.", "normal"))

    # --- Analysis Summary ---
    report.append(("\n\n--- ANALYSIS SUMMARY ---\n", "header"))
    report.append((f"  - Sequence Length: {seq_len:,} bp\n", "normal"))
    report.append((f"  - Analysis Time:   {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n", "normal"))
    
    return report

# ==============================================================================
# 2. THE USER INTERFACE (Tkinter Application)
# ==============================================================================

class DnaProfilerApp:
    def __init__(self, root, model_dict, expert_rules, disease_db):
        self.root = root
        self.model_dict = model_dict
        self.expert_rules = expert_rules
        self.disease_db = disease_db
        
        self.root.title("DNA Repeat Profiler - ML Powered")
        self.root.geometry("850x700")
        
        self.header_font = font.Font(family="Helvetica", size=12, weight="bold")
        self.subheader_font = font.Font(family="Helvetica", size=10, weight="bold")
        self.normal_font = font.Font(family="Helvetica", size=10)
        
        input_frame = tk.Frame(root, padx=10, pady=10)
        input_frame.pack(fill=tk.X)
        
        tk.Label(input_frame, text="Enter DNA Sequence:", font=self.header_font).pack(anchor='w')
        self.input_text = scrolledtext.ScrolledText(input_frame, height=8, wrap=tk.WORD, font=self.normal_font)
        self.input_text.pack(fill=tk.X, expand=True)
        
        control_frame = tk.Frame(root, padx=10, pady=5)
        control_frame.pack(fill=tk.X)
        
        analyze_button = tk.Button(control_frame, text="Run ML & Rule Analysis", command=self.perform_analysis, font=self.header_font, bg="#4CAF50", fg="white")
        analyze_button.pack(side=tk.LEFT)

        clear_button = tk.Button(control_frame, text="Clear", command=self.clear_fields)
        clear_button.pack(side=tk.LEFT, padx=10)
        
        sample_button = tk.Button(control_frame, text="Load Huntington's Sample", command=self.load_sample)
        sample_button.pack(side=tk.RIGHT)
        
        output_frame = tk.Frame(root, padx=10, pady=10)
        output_frame.pack(fill=tk.BOTH, expand=True)

        tk.Label(output_frame, text="Analysis Report:", font=self.header_font).pack(anchor='w')
        self.output_text = scrolledtext.ScrolledText(output_frame, wrap=tk.WORD, state='disabled', font=self.normal_font)
        self.output_text.pack(fill=tk.BOTH, expand=True)
        
        self.output_text.tag_config("header", font=self.header_font, foreground="#000080")
        self.output_text.tag_config("subheader", font=self.subheader_font, foreground="#333333")
        self.output_text.tag_config("risk_high", font=self.header_font, foreground="#C70039")
        self.output_text.tag_config("risk_low", font=self.header_font, foreground="#228B22")
        self.output_text.tag_config("normal", font=self.normal_font)

    def load_sample(self):
        self.input_text.delete('1.0', tk.END)
        # Sequence with 45 continuous CAG repeats
        hd_dna = "AGCTTG" + ("CAG" * 45) + "TTACGCAT" * 5
        self.input_text.insert('1.0', hd_dna)

    def clear_fields(self):
        self.input_text.delete('1.0', tk.END)
        self.output_text.config(state='normal')
        self.output_text.delete('1.0', tk.END)
        self.output_text.config(state='disabled')

    def perform_analysis(self):
        dna_sequence = self.input_text.get('1.0', tk.END).strip()
        
        self.output_text.config(state='normal')
        self.output_text.delete('1.0', tk.END)
        
        if not dna_sequence:
            self.output_text.insert(tk.END, "Please enter a DNA sequence to analyze.", "risk_high")
            self.output_text.config(state='disabled')
            return

        self.output_text.insert(tk.END, "Running Machine Learning Inference...\n\n", "normal")
        self.root.update()

        report_parts = generate_report(dna_sequence, self.model_dict, self.expert_rules, self.disease_db)
        
        self.output_text.delete('1.0', tk.END)
        for text, tag in report_parts:
            self.output_text.insert(tk.END, text, tag)

        self.output_text.config(state='disabled')

# ==============================================================================
# 3. APPLICATION STARTUP
# ==============================================================================

if __name__ == "__main__":
    print("🚀 Initializing ML-Powered DNA Profiler Application...")
    model_dict, expert_rules, disease_db = load_assets()
    
    if model_dict is not None and expert_rules is not None:
        root = tk.Tk()
        app = DnaProfilerApp(root, model_dict, expert_rules, disease_db)
        print("✅ Application ready.")
        root.mainloop()
    else:
        print(disease_db)