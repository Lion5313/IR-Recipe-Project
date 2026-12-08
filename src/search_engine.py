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

# Test preprocessing
sample_text = "Chicken, tomatoes, onions, and roasted vegetable"

print("\nOriginal text:", sample_text)

print("\nPreprocessed text:", preprocess_text(sample_text))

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

# Testing the above

print("\nOriginal and preprocessed docs:")

for i in range(5):

    print("\nOriginal:", recipes["SearchText"].iloc[i])

    print("Preprocessed:", recipes["ProcessedText"].iloc[i])

# Inspect dataset

#Display basic info
print("Dataset shape:", recipes.shape)

#Display all column names 
print("\nColumn names:")

for column in recipes.columns:
    print(column)

# Inspect columns relevant to search engine functionality

# We're accessing the dataframe here. Accessing columns with recipes["name"] or multiple frames using a list
# ex. recipes[["name", recipeingerdientparts"]]
print("\nSample recipe data:")

print(recipes[[
    "Name",
    "RecipeIngredientParts",
    "Keywords",
    "RecipeCategory"
]].head(5).to_string(index=False))  # Display first 5 rows of relevant columns

# Check for missing values in important columns
print("\nMissing values:")

print(recipes[[
    "Name",
    "RecipeIngredientParts",
    "Keywords",
    "RecipeCategory"
]].isnull().sum())  # Display count of missing values in each relevant column

# Placeholder user search bar 
query = input("\nEnter search query:")

preprocessed_query = preprocess_text(query)

print("\nOriginal query:", query)
print("\nProcessed query:", preprocessed_query)

# Convert preprocessed query into TF-IDF vector
query_vector = vectorizer.transform([preprocessed_query])

print("/nQuery vector shape:")
print(query_vector.shape)  # Display shape of the query vector

print("\nNumber of non-zero query weights:")
print(query_vector.nnz)  # Display number of non-zero weights in the query vector

print("\nQuery vector data type:")

for index, weight in zip(
    query_vector.indices,
    query_vector.data
):
    print(feature_names[index], round(weight, 4))  # Display each term and its weight in the query vector

# Calculate similarity between query vector and every recipe vector
similarity_scores = cosine_similarity(
    query_vector,
    tfidf_matrix
).flatten() # Flatten the resulting array to a 1D array

print("\nSimilarity scores shape:")
print(similarity_scores.shape)  # Display shape of the similarity scores array

print("\nFirst 10 similarity scores:")
print(similarity_scores[:10])  # Display the first 10 similarity scores

print("\nHighest similarity score:")
print(similarity_scores.max())  # Display the highest similarity score

print("\nNumber of matching recipes:")
print(np.count_nonzero(similarity_scores > 0))  # Display the number of non-zero similarity scores

# Sort recipe indices by decending similarity
ranked_indices = np.argsort(similarity_scores)[::-1]  # Sort indices in descending order

# Remove recipes with no matching terms (similarity score of 0)
ranked_indices = [
    index for index in ranked_indices
    if similarity_scores[index] > 0
]

# Select the top 10 matching recipes
top_k = 10
top_indices = ranked_indices[:top_k]

# Display the top matching recipes
print("\nTop matching recipes:")

if len(top_indices) == 0:
    print("No matching recipes found.")

else:
    for rank, index in enumerate(top_indices, start=1):

        recipe = recipes.iloc[index]
        score = similarity_scores[index]

        print(f"\nRank {rank}")
        print(f"Recipe: {recipe['Name']}")
        print(f"Ingredients: {','.join(recipe['IngredientList'])}")
        print(f"Similarity Score: {score:.4f}")

