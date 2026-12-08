import pandas as pd
from pathlib import Path
import re
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Initialize stemmer
stemmer = PorterStemmer()
stop_words = ENGLISH_STOP_WORDS


# Locate project's root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Locate CSV file
DATA_PATH = BASE_DIR / "data" / "recipes.csv"

# Load CSV into DataFrame
# Dataframe is basically a spreadsheet-like data structure in Python, provided by the 
# pandas library. It has rows and columns that lets us access and manipulate data.
recipes = pd.read_csv(DATA_PATH, nrows=5000)  # Load first 1000 rows for testing purposes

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
recipes["IngredientList"] = recipes["RecipeIngredientParts"].apply(
    extract_ingredients
)

# Combine recipe names and ingredients into searchable documents
recipes["SearchText"] = (
    recipes["Name"].fillna("") + " " +  # fillna puts empty space in place of empty values
    recipes["IngredientList"].apply(" ".join) # convert list of strings into a single string
)

# Preprocess all searchable docs
recipes["ProcessedText"] = recipes["SearchText"].apply(
    preprocess_text
)

# Initialize TF-IDF vectorizer
vectorizer = TfidfVectorizer()

# Generate TF-IDF document-term matrix
tfidf_matrix = vectorizer.fit_transform(
    recipes["ProcessedText"]
)

print("\nTF-IDF matrix shape:")
print(tfidf_matrix.shape)  # Display shape of the TF-IDF matrix

print("\nVocabulary size:")
print(len(vectorizer.vocabulary_))  # Display size of the vocabulary

print("\nMatrix data type:")
print(type(tfidf_matrix)) # Display data type of the TF-IDF matrix

print("\nNumber of non-zero values:")
print(tfidf_matrix.nnz)  # Display number of non-zero values in the TF-IDF matrix

# Retrieve vocab terms
feature_names = vectorizer.get_feature_names_out()

print("\nFirst 30 vocabulary terms:")
print(feature_names[:30])

# Print first recipe's TF-IDF vector
first_recipe_vector = tfidf_matrix[0]

print("\nRecipe:")
print(recipes["Name"].iloc[0])

print("\nTerm weights:")

for index, weight in zip(
    first_recipe_vector.indices,
    first_recipe_vector.data
):
    print(feature_names[index], round(weight, 4))

# applicable search function 
def search_recipes(query, top_k=5): # changing top_k dictates how many results are displayed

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
    # Select the top 10 matching recipes
    top_indices = ranked_indices[:top_k]

    # Get all matching recipes
    results = recipes.iloc[top_indices].copy()

    # Add similarity scores column to the results 
    results["SimilarityScore"] = similarity_scores[top_indices]

    return results

while True:

    query = input("\nEnter a search query (or 'exit'): ")

    if query.lower().strip() == "exit":
        break

    results = search_recipes(query)

    if results.empty:
        print("No matching recipes found.")

    else:
        print(results[["Name", "SimilarityScore"]])
