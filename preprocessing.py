# cleaning, transforming, organizing the raw data
import nltk
from nltk import word_tokenize

#
# Row/Column Edits
#
def rename_columns(df):
    df.rename(columns={"RecipeInstructions": "steps"}, inplace=True)
    df.rename(columns={"RecipeIngredientParts": "ingredients"}, inplace=True)
    df.rename(columns={"Keywords": "keywords"}, inplace=True)
    df.rename(columns={"TotalTime": "minutes"}, inplace=True)

    df.rename(columns={"RecipeId": "id"}, inplace=True)
    df.rename(columns={"Name": "name"}, inplace=True)

def remove_unwanted_columns(df):
    return df[["id", "name", "steps", "ingredients", "keywords", "minutes"]]

def remove_unwanted_rows(df):
    df = df[df["steps"].notna()]
    df = df[df["ingredients"].notna()]
    df = df[df["keywords"].notna()]
    return df


#
# Parsing
#
def parse_raw_row(row):
    for col in ["steps", "ingredients", "keywords"]:
        # Transformation Process
        # - Lowercase and lemmatize both create sets, eliminating duplicates

        tokenize(row, col)
        stopwords(row, col)
        custom_word_removal(row, col)
        lowercase(row, col)
        lemmatize(row, col)
        #print(row[col])

    pt_time_to_int(row, "minutes")

    return row

def tokenize(row, col):
    tokens = word_tokenize(row[col])
    row[col] = tokens

def stopwords(row, col):
    stopwords = set(nltk.corpus.stopwords.words("english"))

    no_stopwords = [w for w in row[col] if w not in stopwords]
    row[col] = no_stopwords

def custom_word_removal(row, col):
    # NOTE: Removing token "c" is important, but doing a lowercase transformation is not valid until
    # this step happens. Since, there is a "c" token at the beginning of certain entries, yet there
    # also exists "C" for Celsius.
    #
    remove_words = ["'", "!", "\"", "[", "]", ",", ".", "(", ")", "''", "``", "c", "Food.com"]

    row[col] = [w for w in row[col] if w not in remove_words]

def lowercase(row, col):
    lowercase = set([w.lower() for w in row[col]])
    row[col] = lowercase

def lemmatize(row, col):
    wnl = nltk.WordNetLemmatizer()
    lem = set([wnl.lemmatize(w) for w in row[col]])
    row[col] = lem

def pt_time_to_int(row, col):
    string = row[col]
    string = string.replace("PT", "")
    minutes = 0

    index = 0
    for char_multiplier in [["H", 60], ["M", 1]]:
        char = char_multiplier[0]
        multiplier = char_multiplier[1]

        time_index = string.find(char)
        if time_index > index:
            hour_string = string[index:time_index]
            index = time_index+1
            minutes += int(hour_string) * multiplier

    row[col] = minutes