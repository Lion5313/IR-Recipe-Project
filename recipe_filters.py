"""Rule-based filters for the existing Food.com recipe DataFrame.

Ingredient matching is approximate, not an allergy safety guarantee.
"""
from preprocessing import rename_columns, remove_unwanted_columns, remove_unwanted_rows, parse_raw_row

import re
import pandas as pd
from recipe_filters import filter_recipes

ALLERGENS = {
    'milk': 'milk|dairy|butter|cheese|cream|yogurt|yoghurt|whey|casein|caseinate|ghee|lactose',
    'egg': 'egg|eggs|mayonnaise|mayo|albumin|meringue',
    'peanut': 'peanut|peanuts|groundnut|groundnuts|arachis',
    'tree nut': 'almond|almonds|cashew|cashews|walnut|walnuts|pecan|pecans|pistachio|pistachios|hazelnut|hazelnuts|macadamia|macadamias|nut|nuts|praline|marzipan',
    'soy': 'soy|soya|soybean|soybeans|tofu|edamame|tempeh|miso',
    'wheat': 'wheat|flour|bread|breadcrumbs|pasta|noodle|noodles|semolina|bulgur|seitan|couscous|cracker|crackers',
    'gluten': 'wheat|flour|bread|breadcrumbs|pasta|noodle|noodles|semolina|bulgur|seitan|couscous|barley|rye|malt|cracker|crackers',
    'fish': 'fish|salmon|tuna|cod|anchovy|anchovies|sardine|sardines|tilapia|trout|haddock|worcestershire',
    'shellfish': 'shellfish|shrimp|prawn|prawns|crab|lobster|clam|clams|mussel|mussels|oyster|oysters|scallop|scallops|crayfish',
    'sesame': 'sesame|tahini|benne',
}
ALIASES = {'dairy':'milk', 'eggs':'egg', 'peanuts':'peanut', 'tree nuts':'tree nut', 'nuts':'tree nut', 'soybeans':'soy'}
CUISINES = {
    'italian': {'italian', 'italy'}, 'mexican': {'mexican', 'mexico'},
    'chinese': {'chinese', 'china'}, 'indian': {'indian', 'india'},
    'japanese': {'japanese', 'japan'}, 'thai': {'thai', 'thailand'},
    'french': {'french', 'france'}, 'greek': {'greek', 'greece'},
    'korean': {'korean', 'korea'}, 'american': {'american', 'usa'},
    'spanish': {'spanish', 'spain'}, 'vietnamese': {'vietnamese', 'vietnam'},
    'mediterranean': {'mediterranean'}, 'caribbean': {'caribbean'},
    'middle eastern': {'middle eastern', 'middle east'},
}

def tokens(value):
    """Accept the unordered sets produced by preprocessing.py or raw text."""
    if isinstance(value, (set, list, tuple, frozenset)):
        value = ' '.join(map(str, value))
    elif pd.isna(value):
        return set()
    return set(re.findall(r'[a-z0-9]+', str(value).lower()))

def filter_allergens(df, avoid_allergens=None):
    if not avoid_allergens:
        return df.copy()
    if isinstance(avoid_allergens, str):
        avoid_allergens = [avoid_allergens]
    blocked = set()
    for allergen in avoid_allergens:
        key = allergen.strip().lower().replace('_', ' ')
        key = ALIASES.get(key, key)
        if key not in ALLERGENS:
            raise ValueError(f'Unsupported allergen: {allergen}. Choose from {list(ALLERGENS)}')
        blocked.update(ALLERGENS[key].split('|'))
    def passes(row):
        ingredients = tokens(row['ingredients'])
        # Also check name and instructions for clues omitted from ingredients.
        evidence = ingredients | tokens(row['name']) | tokens(row['steps'])
        return bool(ingredients) and not bool(evidence & blocked)
    return df.loc[df.apply(passes, axis=1)].copy() if not df.empty else df.copy()

def filter_cuisine(df, cuisine=None):
    if not cuisine or cuisine.strip().lower() in {'any', 'all'}:
        return df.copy()
    wanted = cuisine.strip().lower()
    aliases = next((v for k,v in CUISINES.items() if wanted == k or wanted in v), None)
    if aliases is None:
        raise ValueError(f'Unsupported cuisine: {cuisine}')
    def matches(value):
        words = tokens(value)
        # Multiword tags are approximate because preprocessing discards order.
        return any(tokens(alias) <= words for alias in aliases)
    return df.loc[df['keywords'].map(matches)].copy()

def get_difficulty(minutes):
    """Project heuristic based on total time, not actual cooking skill."""
    try:
        minutes = float(minutes)
    except (TypeError, ValueError):
        return 'unknown'
    if pd.isna(minutes) or minutes <= 0 or minutes == float('inf'):
        return 'unknown'
    if minutes <= 30:
        return 'easy'
    if minutes <= 60:
        return 'medium'
    return 'hard'

def filter_difficulty(df, difficulty=None):
    if not difficulty or difficulty.strip().lower() in {'any', 'all'}:
        return df.copy()
    wanted = difficulty.strip().lower()
    if wanted not in {'easy', 'medium', 'hard'}:
        raise ValueError('Difficulty must be easy, medium, or hard.')
    return df.loc[df['minutes'].map(get_difficulty) == wanted].copy()

def filter_recipes(df, avoid_allergens=None, cuisine=None, difficulty=None):
    """Apply all requested rules (AND); preserve original columns and index."""
    required = {'id', 'name', 'steps', 'ingredients', 'keywords', 'minutes'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'Missing recipe columns: {sorted(missing)}')
    result = filter_allergens(df, avoid_allergens)
    result = filter_cuisine(result, cuisine)
    return filter_difficulty(result, difficulty)

if __name__ == '__main__':
    # Synthetic data in the exact shape produced by the existing loader.
    sample = pd.DataFrame([
        dict(id=1, name='Chicken rice', steps={'cook'}, ingredients={'chicken','rice'}, keywords={'chinese'}, minutes=25),
        dict(id=2, name='Peanut chicken', steps={'cook'}, ingredients={'chicken','peanut'}, keywords={'chinese'}, minutes=20),
        dict(id=3, name='Tomato rice', steps={'cook'}, ingredients={'tomato','rice'}, keywords={'italian'}, minutes=20),
        dict(id=4, name='Slow chicken', steps={'cook'}, ingredients={'chicken'}, keywords={'chinese'}, minutes=90),
    ])
    result = filter_recipes(sample, ['peanut'], 'chinese', 'easy')
    assert result['id'].tolist() == [1]
    assert filter_allergens(sample, ['peanut'])['id'].tolist() == [1,3,4]
    assert filter_cuisine(sample, 'italian')['id'].tolist() == [3]
    assert filter_difficulty(sample, 'hard')['id'].tolist() == [4]
    assert filter_recipes(sample, cuisine='thai').empty
    assert len(sample) == 4
    print(result[['id', 'name', 'minutes']].to_string(index=False))
    print('All sample tests passed.')
