import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Your exact Top 10 Features and Importance Scores
data = {
    'Feature': [
        'CAG Max Consecutive Run', 
        'CTG Max Consecutive Run', 
        'GGGGCC Total Count', 
        'CCG Density per kb', 
        'CAG Density per kb',
        'CTG Density per kb',
        'GAA Density per kb',
        'CTG Total Count',
        'ATTCT Density per kb',
        'ATTTC Density per kb'
    ],
    'Importance Score': [
        0.157456, 0.122332, 0.082670, 0.073914, 0.048282, 
        0.046620, 0.043554, 0.035967, 0.034364, 0.033638
    ]
}

df = pd.DataFrame(data)

# Sort values so the most important is at the top of the chart
df = df.sort_values('Importance Score', ascending=False)

# Create the Bar Chart
plt.figure(figsize=(11, 7))
sns.barplot(x='Importance Score', y='Feature', data=df, palette='magma')

# Make it look professional for a research paper
plt.title('Top 10 XGBoost Features for Pathogenic Gene Classification', fontsize=14, fontweight='bold')
plt.xlabel('Relative Importance (Contribution to Model Decision)', fontsize=12)
plt.ylabel('Engineered Genomic Feature', fontsize=12)

# Add the exact numbers to the end of each bar for extra detail
for index, value in enumerate(df['Importance Score']):
    plt.text(value + 0.002, index, f'{value:.3f}', va='center', fontsize=10)

plt.tight_layout()

# Save the image
plt.savefig('feature_importance_top10.png', dpi=300, bbox_inches='tight')
print("✅ Chart saved as feature_importance_top10.png! Paste this into your paper.")
plt.show()