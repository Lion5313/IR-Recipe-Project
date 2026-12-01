# data collection, send to preprocessing
#
# NOTE: Download the .csv file from the Discord, place it next to these two python files.
#
# Run me to start.
# The df at the end of main is the data you want.
# It will contain the following columns:
#
#   Index(['id', 'name', 'steps', 'ingredients', 'keywords', 'seconds'], dtype='str')
#
#   id:             int
#   name:           string, name of the food
#   steps:          steps after nlkt, lemmatization, etc.
#   ingredients:    ingredients after nlkt, lem...
#   keywords:       list of tokens featured in the csv, figured it would work
#   minutes:        estimated amount of minutes to finish, ignores seconds entirely
#

from preprocessing import rename_columns, remove_unwanted_columns, remove_unwanted_rows, parse_raw_row

import pandas as pd

# Amount of rows you want to parse
PARSE_COUNT = 1759

def main():
    # Load file, parse every row
    df = pd.read_csv("recipes.csv", delimiter=",", nrows=PARSE_COUNT)
    rename_columns(df)
    df = remove_unwanted_columns(df)
    df = remove_unwanted_rows(df)

    # Some columns go from string to list data,
    # so I decided to hold a temporary DataFrame to store that data row-by-row
    # until it is ready to be pushed into the main, all at once.
    temp_df = None
    for i in range(len(df)):
        row = parse_raw_row(df.iloc[i])  # Get a series/row after its corpus parsing

        if i == 0:
            temp_df = pd.DataFrame(columns=row.index)
        temp_df.loc[df.index.tolist()[i]] = row

    # Push temporary columns into the main DataFrame all at once
    for col in ["steps", "ingredients", "keywords", "minutes"]:
        df[col] = temp_df[col]
    temp_df = None

    # Data collection ends, do what you want with df.
    print(df)
    #row_parsing_done(df)

# Input row of df for combined tokens
def get_collective_token_list(row):
    return set(row["steps"] | row["ingredients"] | row["keywords"] | row["description"])

main()