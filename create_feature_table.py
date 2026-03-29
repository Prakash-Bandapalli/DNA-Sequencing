import pandas as pd
from Bio import Entrez, SeqIO
import time
import os
import ssl
import urllib.error
import re

# --- Configuration ---
Entrez.email = "student@example.com"
OUTPUT_CSV = 'ml_training_data_opti.csv'

# --- SSL FIX ---
if (not os.environ.get('PYTHONHTTPSVERIFY', '') and
    getattr(ssl, '_create_unverified_context', None)):
    ssl._create_default_https_context = ssl._create_unverified_context

def fetch_cds_sequence_by_id(gene_id):
    """
    Fetches the primary coding sequence (CDS) for a specific NCBI Gene ID.
    This version includes the critical fix to convert the ID to a string.
    """
    try:
        # --- THE FIX IS HERE ---
        # We must convert the numeric gene_id to a string for the Entrez query.
        gene_id_str = str(gene_id)
        
        # 1. Use the Gene ID to find the related nucleotide sequences (like NM_...)
        handle = Entrez.elink(dbfrom="gene", db="nuccore", id=gene_id_str, linkname="gene_nuccore_refseqrna")
        record = Entrez.read(handle)
        handle.close()
        
        if not record[0]['LinkSetDb'] or not record[0]['LinkSetDb'][0]['Link']:
            print(f"  - Warning: No linked RNA sequence found for Gene ID '{gene_id_str}'. Skipping.")
            return None

        seq_id = record[0]['LinkSetDb'][0]['Link'][0]['Id']
        
        # 2. Fetch that sequence directly from the nucleotide database
        handle = Entrez.efetch(db="nuccore", id=seq_id, rettype="fasta", retmode="text")
        seq_record = SeqIO.read(handle, "fasta")
        handle.close()
        
        print(f"  + Success: Found and downloaded sequence for Gene ID {gene_id_str}.")
        time.sleep(0.4) # Be polite to NCBI servers
        return str(seq_record.seq).upper()

    except Exception as e:
        print(f"  - Error fetching sequence for Gene ID '{gene_id}': {e}. Skipping.")
        return None


def calculate_features_v2(dna_sequence, expert_motifs):
    """Calculates numerical features, including total counts AND max consecutive runs."""
    features = {}
    seq_len = len(dna_sequence)
    
    features['length'] = seq_len
    dna_sequence_dna = dna_sequence.replace('U', 'T')
    
    if seq_len > 0:
        gc_count = dna_sequence_dna.count('G') + dna_sequence_dna.count('C')
        features['gc_content'] = (gc_count / seq_len) * 100
    else:
        features['gc_content'] = 0

    for motif in expert_motifs:
        # 1. Total scattered count (your original feature)
        raw_count = dna_sequence_dna.count(motif)
        features[f'{motif}_count'] = raw_count
        
        if seq_len > 0:
            density = (raw_count / seq_len) * 1000
            features[f'{motif}_density_per_kb'] = density
        else:
            features[f'{motif}_density_per_kb'] = 0
            
        # 2. THE FIX: Maximum consecutive run length (The crucial biological feature)
        max_run = 0
        regex_pattern = f'({re.escape(motif)})+'
        for match in re.finditer(regex_pattern, dna_sequence_dna):
            run_count = len(match.group(0)) // len(motif)
            if run_count > max_run:
                max_run = run_count
                
        features[f'{motif}_max_consecutive_run'] = max_run
            
    return features


# --- Main Script Execution ---
if __name__ == "__main__":
    print("--- Running Final Version (V3): Fetching by Gene ID with Bug Fix ---")
    
    positive_df = pd.read_csv('expert_rules.csv')
    negative_df = pd.read_csv('negative_cases.csv')
    
    expert_motifs = positive_df['Motif'].unique().tolist()
    
    positive_df['label'] = 1
    negative_df['label'] = 0

    all_genes_df = pd.concat([
        positive_df[['Gene_Name', 'Gene_ID', 'label']],
        negative_df[['Gene_Name', 'Gene_ID', 'label']]
    ]).drop_duplicates(subset=['Gene_ID']).reset_index(drop=True)

    print(f"Total unique genes to process: {len(all_genes_df)}")

    all_features = []
    
    print("\n--- Fetching DNA and Engineering Features ---")
    
    for index, row in all_genes_df.iterrows():
        gene_name = row['Gene_Name']
        gene_id = row['Gene_ID']
        label = row['label']
        print(f"Processing ({index + 1}/{len(all_genes_df)}): {gene_name} (ID: {gene_id})...")
        
        sequence = fetch_cds_sequence_by_id(gene_id)
        
        if sequence:
            features = calculate_features_v2(sequence, expert_motifs)
            features['Gene_Name'] = gene_name
            features['Is_Repeat_Disease_Gene'] = label
            all_features.append(features)
        else:
            print(f"  - Failed to get sequence for {gene_name}.")

    if not all_features:
        print("\nERROR: No features were generated. Check Gene IDs and internet connection.")
    else:
        final_df = pd.DataFrame(all_features)
        final_df.to_csv(OUTPUT_CSV, index=False)
        print(f"\n--- Complete ---")
        print(f"Successfully created final training dataset at: '{OUTPUT_CSV}'")
        print("You are now ready to run 'train_model.py'.")