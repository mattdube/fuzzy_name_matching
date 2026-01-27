"""
MINIMAL WORKING EXAMPLE - Demonstrating the Index Out of Bounds Fix
====================================================================

This example shows the corrected implementation that handles edge cases
when reversing comma-separated names.
"""

import polars as pl
import polars_distance as pld

print("=" * 80)
print("MINIMAL WORKING EXAMPLE")
print("=" * 80)

# Create a simple DataFrame with various name formats
df = pl.DataFrame({
    'id': [1, 2, 3, 4],
    'name1': [
        'John Smith',      # No comma
        'Smith, Jane',     # Comma-reversed (Last, First)
        'Bob',             # Single name
        'Anderson, James'  # Comma-reversed
    ],
    'name2': [
        'Jon Smith',       # No comma
        'Jane Smith',      # Normal order
        'Bobby',           # Single name
        'Jim Anderson'     # Normal order
    ]
})

print("\nInput DataFrame:")
print(df)
print()

# Step 1: Reverse comma-separated names safely
print("Step 1: Reversing comma-separated names...")
df = df.with_columns([
    pl.when(pl.col('name1').str.contains(','))
    .then(
        # Use null_on_oob=True to handle cases where split doesn't produce 2 parts
        (pl.col('name1').str.split(',').list.get(1, null_on_oob=True).fill_null('').str.strip_chars() + ' ' +
         pl.col('name1').str.split(',').list.get(0, null_on_oob=True).fill_null('').str.strip_chars()).str.strip_chars()
    )
    .otherwise(pl.col('name1'))
    .alias('name1_reversed'),
    
    pl.when(pl.col('name2').str.contains(','))
    .then(
        (pl.col('name2').str.split(',').list.get(1, null_on_oob=True).fill_null('').str.strip_chars() + ' ' +
         pl.col('name2').str.split(',').list.get(0, null_on_oob=True).fill_null('').str.strip_chars()).str.strip_chars()
    )
    .otherwise(pl.col('name2'))
    .alias('name2_reversed')
])

print(df.select(['id', 'name1', 'name1_reversed', 'name2', 'name2_reversed']))
print()

# Step 2: Standardize (lowercase, remove extra spaces)
print("Step 2: Standardizing names...")
df = df.with_columns([
    pl.col('name1_reversed')
    .str.strip_chars()
    .str.to_lowercase()
    .str.replace_all(r'\s+', ' ')
    .alias('name1_std'),
    
    pl.col('name2_reversed')
    .str.strip_chars()
    .str.to_lowercase()
    .str.replace_all(r'\s+', ' ')
    .alias('name2_std')
])

print(df.select(['id', 'name1_std', 'name2_std']))
print()

# Step 3: Calculate Jaro-Winkler similarity
print("Step 3: Calculating Jaro-Winkler similarity...")
df = df.with_columns([
    (1 - pld.col('name1_std').dist_str.jaro_winkler('name2_std'))
    .alias('similarity')
])

print(df.select(['id', 'name1', 'name2', 'similarity']))
print()

# Step 4: Apply threshold
print("Step 4: Applying threshold (>= 0.85)...")
df = df.with_columns([
    (pl.col('similarity') >= 0.85).alias('is_match')
])

print(df.select(['id', 'name1', 'name2', 'similarity', 'is_match']))
print()

print("=" * 80)
print("SUCCESS! No index out of bounds errors.")
print("=" * 80)

# Show summary
matches = df.filter(pl.col('is_match') == True)
print(f"\nMatches: {len(matches)} out of {len(df)} records")
print("\nMatching records:")
for row in matches.iter_rows(named=True):
    print(f"  ID {row['id']}: '{row['name1']}' ↔ '{row['name2']}' (similarity: {row['similarity']:.3f})")

print("\n" + "=" * 80)
print("KEY FIX: Using null_on_oob=True and fill_null('')")
print("=" * 80)
print("""
The fix uses two critical parameters:

1. null_on_oob=True in list.get()
   - Returns null instead of throwing error when index is out of bounds
   
2. fill_null('') 
   - Replaces null values with empty string
   
Example:
   pl.col('name').str.split(',').list.get(1, null_on_oob=True).fill_null('')
   
This safely handles:
   - Names without commas: 'John Smith' → no crash
   - Names with commas: 'Smith, John' → reversed properly
   - Edge cases: 'Bob' → handled gracefully
""")
