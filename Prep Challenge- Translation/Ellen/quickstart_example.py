#!/usr/bin/env python3
"""
Quick Start Example - N-gram Analysis
This is a minimal example to get you started quickly.
"""

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
import matplotlib.pyplot as plt

# ============================================================================
# STEP 1: Load your data
# ============================================================================
print("="*60)
print("QUICK START: N-gram Analysis")
print("="*60)

# TODO: Update this path to your actual data file
DATA_PATH = "/path/to/your/farmer_questions.csv"

print("\n1. Loading data...")
# df = pd.read_csv(DATA_PATH)

# For demo purposes, create sample data
# DELETE THIS SECTION and uncomment the line above when you have real data
df = pd.DataFrame({
    'language': ['english'] * 5 + ['swahili'] * 5,
    'question_text': [
        'How do I treat yellow leaves on maize?',
        'What causes black spots on tomato plants?',
        'When should I apply fertilizer to my crops?',
        'How to control pests on bean plants?',
        'What is the best time to harvest maize?',
        'Jinsi ya kutibu majani ya manjano kwenye mahindi?',
        'Nini kinasababisha madoa meusi kwenye nyanya?',
        'Wakati gani ninapaswa kutumia mbolea kwenye mazao yangu?',
        'Jinsi ya kudhibiti wadudu kwenye maharage?',
        'Ni wakati gani bora wa kuvuna mahindi?'
    ]
})

print(f"   Loaded {len(df)} questions")
print(f"   Languages: {df['language'].unique()}")

# ============================================================================
# STEP 2: Basic text cleaning
# ============================================================================
print("\n2. Cleaning text...")

def clean_text(text):
    """Simple text cleaning."""
    if pd.isna(text):
        return ""
    return str(text).lower().strip()

df['text_clean'] = df['question_text'].apply(clean_text)
print("   ✓ Text cleaned")

# ============================================================================
# STEP 3: Extract bigrams for each language
# ============================================================================
print("\n3. Extracting bigrams (2-word phrases)...")

for language in df['language'].unique():
    print(f"\n--- {language.upper()} ---")
    
    # Filter by language
    lang_texts = df[df['language'] == language]['text_clean'].tolist()
    
    # Extract bigrams
    vectorizer = CountVectorizer(
        ngram_range=(2, 2),  # bigrams only
        min_df=1,            # appear at least once
        max_features=20      # top 20
    )
    
    try:
        X = vectorizer.fit_transform(lang_texts)
        
        # Get bigrams and frequencies
        bigrams = vectorizer.get_feature_names_out()
        frequencies = X.sum(axis=0).A1
        
        # Create DataFrame
        results = pd.DataFrame({
            'bigram': bigrams,
            'frequency': frequencies
        }).sort_values('frequency', ascending=False)
        
        print(f"\nTop 10 bigrams in {language}:")
        print(results.head(10).to_string(index=False))
        
        # Save results
        output_file = f"/mnt/user-data/outputs/{language}_bigrams_quickstart.csv"
        results.to_csv(output_file, index=False)
        print(f"\n✓ Saved to: {output_file}")
        
    except ValueError as e:
        print(f"   ⚠ Not enough data for {language}: {e}")

# ============================================================================
# STEP 4: Create a simple visualization
# ============================================================================
print("\n4. Creating visualization...")

# Visualize English bigrams (modify for your language of interest)
language = 'english'
lang_texts = df[df['language'] == language]['text_clean'].tolist()

vectorizer = CountVectorizer(ngram_range=(2, 2), min_df=1, max_features=10)
X = vectorizer.fit_transform(lang_texts)

bigrams = vectorizer.get_feature_names_out()
frequencies = X.sum(axis=0).A1

# Create bar chart
plt.figure(figsize=(10, 6))
plt.barh(bigrams, frequencies, color='steelblue')
plt.xlabel('Frequency', fontsize=12)
plt.ylabel('Bigram', fontsize=12)
plt.title(f'Top 10 Bigrams in {language.title()}', fontsize=14, fontweight='bold')
plt.tight_layout()

output_plot = f"/mnt/user-data/outputs/{language}_bigrams_plot.png"
plt.savefig(output_plot, dpi=300, bbox_inches='tight')
print(f"✓ Plot saved to: {output_plot}")
plt.close()

# ============================================================================
# STEP 5: Find agricultural terms
# ============================================================================
print("\n5. Finding agricultural terms...")

# Define some agricultural keywords
ag_keywords = {
    'english': ['maize', 'crop', 'plant', 'fertilizer', 'pest', 'harvest', 'leaves'],
    'swahili': ['mahindi', 'mazao', 'mbolea', 'wadudu', 'majani', 'kuvuna']
}

for language in df['language'].unique():
    if language in ag_keywords:
        print(f"\n--- {language.upper()} ---")
        
        # Get all bigrams for this language
        lang_texts = df[df['language'] == language]['text_clean'].tolist()
        
        vectorizer = CountVectorizer(ngram_range=(2, 2), min_df=1)
        X = vectorizer.fit_transform(lang_texts)
        
        bigrams = vectorizer.get_feature_names_out()
        frequencies = X.sum(axis=0).A1
        
        results = pd.DataFrame({
            'bigram': bigrams,
            'frequency': frequencies
        })
        
        # Filter for agricultural terms
        keywords = ag_keywords[language]
        ag_bigrams = results[
            results['bigram'].str.contains('|'.join(keywords), case=False, na=False)
        ].sort_values('frequency', ascending=False)
        
        print(f"Agricultural bigrams in {language}:")
        print(ag_bigrams.head(10).to_string(index=False))
        
        # Save
        output_file = f"/mnt/user-data/outputs/{language}_agricultural_bigrams.csv"
        ag_bigrams.to_csv(output_file, index=False)
        print(f"✓ Saved to: {output_file}")

# ============================================================================
# DONE!
# ============================================================================
print("\n" + "="*60)
print("✅ QUICK START COMPLETE!")
print("="*60)
print("\nYou've successfully:")
print("  ✓ Loaded farmer questions")
print("  ✓ Extracted bigrams by language")
print("  ✓ Created visualizations")
print("  ✓ Found agricultural terms")
print("\nNext steps:")
print("  1. Review the CSV files in /mnt/user-data/outputs/")
print("  2. Look at the plot image")
print("  3. Try the full notebook for more advanced analysis")
print("  4. Read NGRAM_STRATEGY_GUIDE.md for interpretation tips")
print("\nHappy analyzing! 🌾")
print("="*60)
