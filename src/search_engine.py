import pandas as pd
from pathlib import Path
import re
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

import time

# Initialize stemmer
stemmer = PorterStemmer()

# Load stop words
stop_words = ENGLISH_STOP_WORDS


# Locate project's root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Locate CSV file
DATA_PATH = BASE_DIR / "data" / "recipes.csv"

# Load CSV into DataFrame
# Dataframe is basically a spreadsheet-like data structure in Python, provided by the 
# pandas library. It has rows and columns that lets us access and manipulate data.

# Convert ingredient strings into python lists
# Extract individual ingredients from an R-style string
def extract_ingredients(ingredient_string):

    # Handle missing values
    if pd.isna(ingredient_string):
        return []

    # Extract text within quotes 
    ingredients = re.findall(r'"([^"]*)"', ingredient_string)

    return ingredients

# Preprocess text for TF-IDF index 
def preprocess_text(text):

    # Convert text to lowercase
    text = text.lower()

    # Tokenize text and remove punctuation
    tokens = re.findall(r"[a-z]+", text)

    # Remove stopwords
    tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    # Apply stemming 
    tokens = [
        stemmer.stem(word)
        for word in tokens
    ]

    # Convert tokens back into a single string 
    return " ".join(tokens)


# Create a new column containing extracted ingredient lists
# Thanks to pandas library, we can apply a function to an entire column of a DataFrame using the .apply() method.

def initialize_search_engine(nrows=100000):

    # Load recipe dataset
    recipes = pd.read_csv(DATA_PATH, nrows=nrows)

    # Extract ingredients
    recipes["IngredientList"] = recipes[
        "RecipeIngredientParts"
    ].apply(extract_ingredients)

    # Construct searchable documents
    recipes["SearchText"] = (
        recipes["Name"].fillna("") + " " + 
        recipes["IngredientList"].apply(" ".join)
    )

    # Preprocess searchable docs
    recipes["ProcessedText"] = recipes[
        "SearchText"
    ].apply(preprocess_text)

    # Initialize TF-IDF vectorizer
    vectorizer = TfidfVectorizer()

    # Build TF-IDF matrix
    tfidf_matrix = vectorizer.fit_transform(
        recipes["ProcessedText"]
    )

    return recipes, vectorizer, tfidf_matrix

# applicable search function 
def search_recipes(
        query, 
        recipes, 
        vectorizer, 
        tfidf_matrix,
        top_k=10,
        allowed_indices=None # optional parameter for filtering
    ): # changing top_k dictates how many results are displayed

    # Preprocess user query
    preprocessed_query = preprocess_text(query)

    # Convert preprocessed query into TF-IDF vector
    query_vector = vectorizer.transform([preprocessed_query])

    # Calculate cosine similarity between query vector and every recipe vector
    similarity_scores = cosine_similarity(
        query_vector,
        tfidf_matrix
    ).flatten() # Flatten the resulting array to a 1D array

    # Sort recipe indices by decending similarity
    ranked_indices = np.argsort(similarity_scores)[::-1]  # Sort indices in descending order

    # Remove recipes with no matching terms (similarity score of 0)
    ranked_indices = [
        index for index in ranked_indices
        if similarity_scores[index] > 0
    ]

    # Restrict results to recipes that satisfy filters
    if allowed_indices is not None:

        allowed_indices = set(allowed_indices)

        ranked_indices = [
            index for index in ranked_indices
            if index in allowed_indices
        ]

    # Select the top 10 matching recipes
    top_indices = ranked_indices[:top_k]

    # Get all matching recipes
    results = recipes.iloc[top_indices].copy()

    # Add similarity scores column to the results 
    results["SimilarityScore"] = similarity_scores[top_indices]

    return results


def main():

    print("Initializing search engine...")

    start = time.perf_counter() # timing execution time

    recipes, vectorizer, tfidf_matrix = (
        initialize_search_engine()
    )

    end = time.perf_counter()

    print(f"Initialization time: {end - start:.4f} seconds")

    matrix_memory = (
        tfidf_matrix.data.nbytes + 
        tfidf_matrix.indices.nbytes + 
        tfidf_matrix.indptr.nbytes
    )

    print(f"TF-IDF Matrix Memorry: {matrix_memory/ (1024 ** 2):.2f} MB")

    print("Search engine ready!")
    print("Recipes indexed:", len(recipes))

    print("\nIndex Statistics:")
    print("Recipes indexed:", len(recipes))
    print("Vocabulary size:", len(vectorizer.vocabulary_))
    print("Matrix shape:", tfidf_matrix.shape)
    print("Non-zero values:", tfidf_matrix.nnz)

    # Estimate DataFrame memory
    dataframe_memory = recipes.memory_usage(deep=True).sum()

    print(
        f"DataFrame memory: "
        f"{dataframe_memory / (1024 ** 2):.2f} MB"
    )

    while True:

        query = input("\nEnter a search query (or 'exit'): ")

        if query.lower().strip() == "exit":
            break

        start = time.perf_counter()

        results = search_recipes(
            query,
            recipes,
            vectorizer,
            tfidf_matrix
        )

        end = time.perf_counter()
        print(f"Initialization time: {end - start:.4f} seconds")
        
        if results.empty:
            print("No matching recipes found.")

        else:
            print(results[["Name", "SimilarityScore"]])

# main guard; helps with later implementation
if __name__ == "__main__":
    main()