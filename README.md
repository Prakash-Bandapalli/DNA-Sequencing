# DNA Sequencing Repeat Expansion Profiler

A machine learning + expert-rule toolkit for detecting pathogenic DNA repeat expansion patterns linked to genetic disorders.

This project includes:
- Feature extraction from gene sequences
- Training pipeline for a repeat-disease classifier
- GUI app for interactive DNA analysis
- Rule-based clinical verification layer
- Visualization script for top feature importance

## Project Highlights

- Detects high-risk repeat expansion patterns such as CAG, CTG, CGG, GAA and others
- Combines model prediction with medically curated expert thresholds
- Provides both:
  - Desktop GUI workflow
  - Script-based training and evaluation workflow
- Uses engineered genomic features including:
  - Motif counts
  - Motif density per kb
  - Maximum consecutive repeat run
  - GC content and aggregate repeat statistics

## Repository Structure

- updated_app.py  
  ML-powered Tkinter GUI for sequence analysis.

- updated_script.py  
  CLI/testing script for ML + expert-rule inference.

- create_feature_table.py  
  Builds optimized training dataset from known gene IDs.

- train_model.py  
  Trains and evaluates multiple models, handles imbalance, and saves the best model.

- chart.py  
  Generates feature importance bar chart image.

- expert_rules.csv  
  Curated pathogenic motifs and danger thresholds.

- negative_cases.csv  
  Non-repeat-disease gene list for negative class.

- ml_training_data_opti.csv  
  Optimized engineered training dataset.

- disease_gene.xlsx  
  Gene-to-disease association reference database.

## How It Works

1. Build feature table from sequence data
2. Train classifier on engineered features
3. Save best model and scaler artifacts
4. Run inference on new DNA sequence
5. Cross-check ML output with expert clinical repeat rules
6. Produce interpretable risk report

## Setup

1. Clone the repository  
   git clone https://github.com/Prakash-Bandapalli/DNA-Sequencing.git

2. Move into the project directory  
   cd DNA-Sequencing

3. Install dependencies  
   pip install pandas numpy scikit-learn xgboost imbalanced-learn biopython matplotlib seaborn joblib

Note:
- Tkinter is required for the GUI app and is usually included with standard Python installations.
- Python 3.9+ is recommended.

## Usage

### 1) Train a model

Run:
python train_model.py

Expected output:
- Best-performing model selection
- Test metrics (accuracy, confusion matrix, classification report)
- Saved model artifact for inference

### 2) Launch GUI app

Run:
python updated_app.py

In the app:
- Paste a DNA sequence
- Click analysis button
- View ML risk classification + expert-rule verification

### 3) Run script-based inference/demo

Run:
python updated_script.py

### 4) Generate feature importance chart

Run:
python chart.py

This creates:
- feature_importance_top10.png

## Methodology

Feature engineering includes:
- Sequence length
- GC content
- Per-motif count
- Per-motif density per kb
- Per-motif max consecutive run
- Repeat ratios (example: CAG to CTG)
- Total repeats, max repeat count, repeat diversity
- GC high and very high indicator flags

Training strategy includes:
- Class imbalance handling with SMOTE and related methods
- Multiple model comparison:
  - XGBoost
  - Random Forest
  - Logistic Regression
- Best-model selection by evaluation performance

## Clinical Scope

This project is for research and educational use.  
It is not a medical diagnostic tool and should not replace clinical genetic testing or professional medical advice.

## Future Improvements

- Add API service layer for web deployment
- Add reproducible environment file (requirements.txt)
- Add unit tests for feature generation and inference logic
- Add model versioning and experiment tracking
- Expand curated rule base and validation datasets
