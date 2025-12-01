"""
N-gram Analysis for Farmer Questions - Translation Challenge
DataKit Challenge - Producers Direct

This script analyzes farmer questions in multiple languages (English, Swahili, 
Luganda, Nyn) to identify colloquial expressions, build a glossary, and understand
how farmers discuss agricultural topics.
"""

import pandas as pd
import numpy as np
from collections import Counter, defaultdict
import re
from typing import List, Dict, Tuple
import json

# For n-gram extraction
from sklearn.feature_extraction.text import CountVectorizer
import nltk
from nltk import ngrams
from nltk.tokenize import word_tokenize

# For visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Download required NLTK data (run once)
# nltk.download('punkt')
# nltk.download('stopwords')

print("Libraries loaded successfully!")


class FarmerNgramAnalyzer:
    """
    A class to analyze n-grams in farmer questions across multiple languages.
    """
    
    def __init__(self, data_path: str):
        """
        Initialize the analyzer with the dataset.
        
        Args:
            data_path: Path to the CSV file containing farmer questions
        """
        self.df = pd.read_csv(data_path)
        self.ngram_results = {}
        self.glossary = defaultdict(list)
        
    def preprocess_text(self, text: str, language: str = 'english') -> str:
        """
        Clean and preprocess text for n-gram analysis.
        
        Args:
            text: Input text string
            language: Language of the text
            
        Returns:
            Preprocessed text string
        """
        if pd.isna(text):
            return ""
        
        # Convert to lowercase
        text = str(text).lower()
        
        # Remove URLs, emails, phone numbers
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        text = re.sub(r'\S+@\S+', '', text)
        text = re.sub(r'\d{10,}', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def extract_ngrams(self, texts: List[str], n: int = 2, top_k: int = 100) -> List[Tuple[str, int]]:
        """
        Extract top n-grams from a list of texts.
        
        Args:
            texts: List of text strings
            n: Size of n-grams (2 for bigrams, 3 for trigrams)
            top_k: Number of top n-grams to return
            
        Returns:
            List of (ngram, frequency) tuples
        """
        # Combine all texts
        all_ngrams = []
        
        for text in texts:
            if text:
                # Tokenize
                tokens = word_tokenize(text)
                # Generate n-grams
                text_ngrams = list(ngrams(tokens, n))
                all_ngrams.extend(text_ngrams)
        
        # Count frequencies
        ngram_freq = Counter(all_ngrams)
        
        # Return top k
        return ngram_freq.most_common(top_k)
    
    def extract_ngrams_sklearn(self, texts: List[str], n: int = 2, top_k: int = 100,
                               min_df: int = 2) -> pd.DataFrame:
        """
        Extract n-grams using sklearn's CountVectorizer (faster for large datasets).
        
        Args:
            texts: List of text strings
            n: Size of n-grams
            top_k: Number of top n-grams to return
            min_df: Minimum document frequency
            
        Returns:
            DataFrame with n-grams and their frequencies
        """
        # Create vectorizer
        vectorizer = CountVectorizer(
            ngram_range=(n, n),
            min_df=min_df,
            max_features=top_k,
            token_pattern=r'\b\w+\b'
        )
        
        # Fit and transform
        X = vectorizer.fit_transform(texts)
        
        # Get n-grams and frequencies
        ngrams_list = vectorizer.get_feature_names_out()
        frequencies = X.sum(axis=0).A1
        
        # Create DataFrame
        df_ngrams = pd.DataFrame({
            'ngram': ngrams_list,
            'frequency': frequencies
        }).sort_values('frequency', ascending=False)
        
        return df_ngrams
    
    def analyze_by_language(self, language_col: str = 'language', 
                           text_col: str = 'question_text',
                           ngram_sizes: List[int] = [2, 3],
                           top_k: int = 50):
        """
        Analyze n-grams for each language in the dataset.
        
        Args:
            language_col: Column name containing language labels
            text_col: Column name containing question text
            ngram_sizes: List of n-gram sizes to extract
            top_k: Number of top n-grams per language
        """
        results = {}
        
        for language in self.df[language_col].unique():
            print(f"\nAnalyzing {language}...")
            
            # Filter data for this language
            lang_data = self.df[self.df[language_col] == language]
            
            # Preprocess texts
            texts = lang_data[text_col].apply(
                lambda x: self.preprocess_text(x, language)
            ).tolist()
            
            # Remove empty texts
            texts = [t for t in texts if t]
            
            results[language] = {}
            
            # Extract n-grams of different sizes
            for n in ngram_sizes:
                print(f"  Extracting {n}-grams...")
                ngrams_df = self.extract_ngrams_sklearn(texts, n=n, top_k=top_k)
                results[language][f'{n}gram'] = ngrams_df
                
                print(f"  Top 5 {n}-grams:")
                print(ngrams_df.head())
        
        self.ngram_results = results
        return results
    
    def find_agricultural_terms(self, language: str, agricultural_keywords: List[str],
                               context_window: int = 2) -> Dict[str, List[str]]:
        """
        Find n-grams containing agricultural terms and their contexts.
        
        Args:
            language: Language to analyze
            agricultural_keywords: List of agricultural terms to search for
            context_window: Number of words before/after to include
            
        Returns:
            Dictionary mapping keywords to their contexts
        """
        keyword_contexts = defaultdict(list)
        
        # Get text column (adjust based on your data structure)
        lang_data = self.df[self.df['language'] == language]
        
        for _, row in lang_data.iterrows():
            text = self.preprocess_text(row['question_text'], language)
            tokens = word_tokenize(text)
            
            # Find keyword occurrences
            for i, token in enumerate(tokens):
                for keyword in agricultural_keywords:
                    if keyword.lower() in token:
                        # Extract context
                        start = max(0, i - context_window)
                        end = min(len(tokens), i + context_window + 1)
                        context = ' '.join(tokens[start:end])
                        keyword_contexts[keyword].append(context)
        
        return keyword_contexts
    
    def compare_cross_language_patterns(self, term_mappings: Dict[str, List[str]]):
        """
        Compare how the same concept is expressed across languages.
        
        Args:
            term_mappings: Dictionary mapping English terms to their equivalents
                          in other languages
                          e.g., {'maize': ['mahindi', 'corn', 'maize']}
        """
        comparison_results = {}
        
        for english_term, translations in term_mappings.items():
            print(f"\n=== Analyzing: {english_term} ===")
            comparison_results[english_term] = {}
            
            for language, data in self.ngram_results.items():
                # Search in bigrams and trigrams
                relevant_ngrams = []
                
                for n in [2, 3]:
                    if f'{n}gram' in data:
                        df = data[f'{n}gram']
                        # Find n-grams containing any translation
                        for trans in translations:
                            matching = df[df['ngram'].str.contains(trans, case=False, na=False)]
                            if not matching.empty:
                                relevant_ngrams.append(matching)
                
                if relevant_ngrams:
                    combined = pd.concat(relevant_ngrams).drop_duplicates()
                    comparison_results[english_term][language] = combined
                    print(f"\n{language}:")
                    print(combined.head(10))
        
        return comparison_results
    
    def build_colloquial_glossary(self, min_frequency: int = 5) -> pd.DataFrame:
        """
        Build a glossary of colloquial vs formal agricultural terms.
        
        Args:
            min_frequency: Minimum frequency for inclusion
            
        Returns:
            DataFrame with colloquial terms and their contexts
        """
        glossary_entries = []
        
        for language, data in self.ngram_results.items():
            for ngram_type, df in data.items():
                # Filter by frequency
                df_filtered = df[df['frequency'] >= min_frequency]
                
                for _, row in df_filtered.iterrows():
                    glossary_entries.append({
                        'language': language,
                        'ngram_type': ngram_type,
                        'expression': row['ngram'],
                        'frequency': row['frequency'],
                        'category': 'to_classify'  # Manual classification needed
                    })
        
        glossary_df = pd.DataFrame(glossary_entries)
        return glossary_df
    
    def visualize_top_ngrams(self, language: str, n: int = 2, top_k: int = 20):
        """
        Visualize top n-grams for a given language.
        
        Args:
            language: Language to visualize
            n: N-gram size
            top_k: Number of top n-grams to show
        """
        if language not in self.ngram_results:
            print(f"No data for language: {language}")
            return
        
        ngram_key = f'{n}gram'
        if ngram_key not in self.ngram_results[language]:
            print(f"No {ngram_key} data for {language}")
            return
        
        df = self.ngram_results[language][ngram_key].head(top_k)
        
        plt.figure(figsize=(12, 8))
        plt.barh(range(len(df)), df['frequency'])
        plt.yticks(range(len(df)), df['ngram'])
        plt.xlabel('Frequency')
        plt.title(f'Top {top_k} {n}-grams in {language}')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(f'/home/claude/{language}_{n}gram_top{top_k}.png', dpi=300, bbox_inches='tight')
        print(f"Visualization saved to /home/claude/{language}_{n}gram_top{top_k}.png")
        plt.close()
    
    def export_results(self, output_dir: str = '/home/claude/ngram_results'):
        """
        Export all n-gram analysis results to CSV files.
        
        Args:
            output_dir: Directory to save results
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        for language, data in self.ngram_results.items():
            for ngram_type, df in data.items():
                filename = f"{language}_{ngram_type}.csv"
                filepath = os.path.join(output_dir, filename)
                df.to_csv(filepath, index=False)
                print(f"Saved: {filepath}")
        
        print(f"\nAll results exported to {output_dir}")


# ============================================================================
# MAIN EXECUTION EXAMPLE
# ============================================================================

if __name__ == "__main__":
    print("="*60)
    print("Farmer N-gram Analysis - Translation Challenge")
    print("="*60)
    
    # UPDATE THIS PATH to your actual data file
    DATA_PATH = "/path/to/your/farmer_questions.csv"
    
    # Initialize analyzer
    print("\n1. Loading data...")
    # analyzer = FarmerNgramAnalyzer(DATA_PATH)
    
    # For demonstration, create sample data structure
    print("   (Using sample data structure - replace with your actual data)")
    
    # STEP 2: Analyze n-grams by language
    print("\n2. Analyzing n-grams by language...")
    # analyzer.analyze_by_language(
    #     language_col='language',
    #     text_col='question_text',
    #     ngram_sizes=[2, 3],
    #     top_k=100
    # )
    
    # STEP 3: Find agricultural term contexts
    print("\n3. Finding agricultural term contexts...")
    agricultural_keywords = [
        'maize', 'corn', 'mahindi',  # Crop names
        'pest', 'disease', 'insect',  # Problems
        'fertilizer', 'mbolea',       # Inputs
        'harvest', 'planting',        # Activities
        'rain', 'drought', 'mvua'     # Weather
    ]
    
    # For each language, find contexts
    # contexts = analyzer.find_agricultural_terms(
    #     language='swahili',
    #     agricultural_keywords=agricultural_keywords
    # )
    
    # STEP 4: Compare cross-language patterns
    print("\n4. Comparing cross-language patterns...")
    term_mappings = {
        'maize': ['maize', 'corn', 'mahindi', 'emmwanyi'],
        'pest': ['pest', 'wadudu', 'insect'],
        'fertilizer': ['fertilizer', 'mbolea'],
        'rain': ['rain', 'mvua']
    }
    
    # comparison = analyzer.compare_cross_language_patterns(term_mappings)
    
    # STEP 5: Build glossary
    print("\n5. Building colloquial glossary...")
    # glossary = analyzer.build_colloquial_glossary(min_frequency=5)
    # glossary.to_csv('/home/claude/colloquial_glossary.csv', index=False)
    # print(f"Glossary saved with {len(glossary)} entries")
    
    # STEP 6: Visualize results
    print("\n6. Creating visualizations...")
    # analyzer.visualize_top_ngrams(language='english', n=2, top_k=20)
    # analyzer.visualize_top_ngrams(language='swahili', n=2, top_k=20)
    
    # STEP 7: Export all results
    print("\n7. Exporting results...")
    # analyzer.export_results(output_dir='/home/claude/ngram_results')
    
    print("\n" + "="*60)
    print("Analysis complete!")
    print("="*60)
    print("\nNext steps:")
    print("1. Review the exported n-gram CSVs")
    print("2. Manually classify colloquial vs formal terms")
    print("3. Look for patterns in how farmers describe agricultural concepts")
    print("4. Build mappings for translation improvements")
