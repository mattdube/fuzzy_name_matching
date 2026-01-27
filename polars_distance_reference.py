"""
QUICK REFERENCE: Using polars_distance for Jaro-Winkler Similarity
===================================================================

IMPORTANT: The polars_distance library returns DISTANCE (0-1 where 0 is identical),
not similarity. To get similarity, subtract from 1.

Correct Syntax:
--------------
import polars as pl
import polars_distance as pld

df = pl.DataFrame({
    'name1': ['John Smith', 'Jane Doe'],
    'name2': ['Jon Smith', 'Jane Doe']
})

# Calculate Jaro-Winkler SIMILARITY (1 = identical, 0 = completely different)
result = df.with_columns([
    (1 - pld.col('name1').dist_str.jaro_winkler('name2')).alias('similarity')
])

print(result)
# Output:
# ┌────────────┬──────────┬────────────┐
# │ name1      │ name2    │ similarity │
# ├────────────┼──────────┼────────────┤
# │ John Smith │ Jon Sm...│ 0.96       │
# │ Jane Doe   │ Jane Doe │ 1.0        │
# └────────────┴──────────┴────────────┘


Key Points:
----------
1. Import: import polars_distance as pld
2. Syntax: pld.col('column_name').dist_str.jaro_winkler('other_column')
3. Returns: DISTANCE (0-1), so use (1 - distance) for SIMILARITY
4. Available methods:
   - .dist_str.jaro_winkler()  # Jaro-Winkler distance
   - .dist_str.levenshtein()   # Levenshtein distance
   - .dist_str.damerau_lev()   # Damerau-Levenshtein distance
   - .dist_str.hamming()       # Hamming distance

Installation:
------------
pip install polars-distance


Common Mistakes to Avoid:
------------------------
❌ Wrong: pl.col('name1').str.jaro_winkler('name2')
   (This uses built-in polars, may not exist in all versions)

❌ Wrong: pld.col('name1').dist_str.jaro_winkler('name2')
   (Missing the (1 - ...) to convert distance to similarity)

✓ Correct: (1 - pld.col('name1').dist_str.jaro_winkler('name2'))


Example with Filtering:
-----------------------
# Filter rows where similarity >= 0.85
matches = df.with_columns([
    (1 - pld.col('name1').dist_str.jaro_winkler('name2')).alias('similarity')
]).filter(
    pl.col('similarity') >= 0.85
)


Performance Notes:
-----------------
- polars_distance is highly optimized and vectorized
- Much faster than row-by-row string comparison
- Works seamlessly with polars lazy evaluation
- Can handle millions of comparisons efficiently


Complete Working Example:
------------------------
"""

import polars as pl
import polars_distance as pld

def demo_jaro_winkler():
    # Sample data
    df = pl.DataFrame({
        'id': [1, 2, 3, 4, 5],
        'source1': [
            'John Smith',
            'Jane Doe', 
            'Robert Brown',
            'Michael Johnson',
            'Mary Williams'
        ],
        'source2': [
            'Jon Smith',      # Very similar
            'Jane Doe',       # Identical
            'Bob Brown',      # Moderate similarity
            'Mike Johnson',   # Moderate similarity
            'Alice Cooper'    # Very different
        ]
    })
    
    # Calculate similarity
    result = df.with_columns([
        (1 - pld.col('source1').dist_str.jaro_winkler('source2')).alias('jw_similarity')
    ])
    
    # Add match indicator (threshold = 0.85)
    result = result.with_columns([
        (pl.col('jw_similarity') >= 0.85).alias('is_match')
    ])
    
    print("Results:")
    print(result)
    print(f"\nTotal matches: {result['is_match'].sum()} out of {len(result)}")
    
    return result


if __name__ == "__main__":
    demo_jaro_winkler()
