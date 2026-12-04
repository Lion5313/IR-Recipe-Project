import pandas as pd
from pathlib import Path
import re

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

