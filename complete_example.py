"""
Complete Working Example: Using compare_names_optimized() on a DataFrame
========================================================================

This example demonstrates how to use the optimized name matching function
on a polars DataFrame with realistic data.
"""

import polars as pl
from name_matcher_advanced import compare_names_optimized


# ==============================================================================
# EXAMPLE 1: Basic Usage with Small Dataset
# ==============================================================================

def example_basic():
    """Simple example with a small DataFrame"""
    
    print("=" * 80)
    print("EXAMPLE 1: Basic Usage")
    print("=" * 80)
    
    # Create sample DataFrame - typical use case: matching records from two sources
    df = pl.DataFrame({
        'record_id': [1, 2, 3, 4, 5, 6, 7, 8],
        'customer_name': [
            'John Smith',           # Should match
            'Smith, Jane',          # Should match (comma-reversed)
            'Michael Johnson',      # Should match (nickname)
            'Williams, Mary',       # Should match
            'Robert Brown',         # Should match (nickname)
            'Alice Cooper',         # Should NOT match (different person)
            'Davis, Thomas',        # Should match
            'Jennifer Wilson',      # Should match (nickname)
        ],
        'vendor_name': [
            'Jon Smith',            # Similar name
            'Jane Smith',           # Comma-reversed format
            'Mike Johnson',         # Nickname variant
            'Maria Williams',       # Similar female name
            'Bob Brown',            # Nickname variant
            'Bob Marley',           # Completely different
            'Tom Davis',            # Nickname variant
            'Jenny Wilson',         # Nickname variant
        ],
        'amount': [1000, 1500, 2000, 1200, 800, 500, 1800, 950]
    })
    
    print("\nInput DataFrame:")
    print(df)
    
    # Call compare_names_optimized
    print("\nProcessing names...")
    result = compare_names_optimized(
        df,
        name1_col='customer_name',
        name2_col='vendor_name',
        result_col='names_match',
        use_multiprocessing=False,  # Small dataset, no need for multiprocessing
        keep_intermediate=False,    # Only keep final result
        chunk_size=1000             # Not used for small datasets but safe to include
    )
    
    print("\n" + "=" * 80)
    print("Results:")
    print("=" * 80)
    print(result)
    
    # Summary statistics
    total_matches = result['names_match'].sum()
    print(f"\nSummary: {total_matches} out of {len(result)} records matched")
    
    # Show matches only
    matches = result.filter(pl.col('names_match') == True)
    print(f"\nMatching Records ({len(matches)}):")
    print(matches.select(['record_id', 'customer_name', 'vendor_name', 'amount']))
    
    # Show non-matches only
    non_matches = result.filter(pl.col('names_match') == False)
    print(f"\nNon-Matching Records ({len(non_matches)}):")
    print(non_matches.select(['record_id', 'customer_name', 'vendor_name', 'amount']))
    
    return result


# ==============================================================================
# EXAMPLE 2: Detailed Analysis with Intermediate Columns
# ==============================================================================

def example_detailed():
    """Show detailed analysis with all intermediate columns"""
    
    print("\n\n" + "=" * 80)
    print("EXAMPLE 2: Detailed Analysis with Intermediate Columns")
    print("=" * 80)
    
    df = pl.DataFrame({
        'id': [1, 2, 3, 4],
        'name_source_a': [
            'John Smith',
            'Jane Doe',
            'Robert Brown',
            'Mary Williams'
        ],
        'name_source_b': [
            'Jon Smith',      # High similarity, same gender
            'John Doe',       # High similarity, DIFFERENT gender
            'Bob Brown',      # Good similarity, same gender
            'Maria Williams'  # Good similarity, same gender
        ]
    })
    
    print("\nInput DataFrame:")
    print(df)
    
    # Keep intermediate columns to see WHY names matched or didn't match
    result = compare_names_optimized(
        df,
        name1_col='name_source_a',
        name2_col='name_source_b',
        result_col='is_match',
        use_multiprocessing=False,
        keep_intermediate=True      # Keep ALL intermediate columns
    )
    
    print("\n" + "=" * 80)
    print("Detailed Results (showing key columns):")
    print("=" * 80)
    
    # Show relevant columns for analysis
    detailed_view = result.select([
        'id',
        'name_source_a',
        'name_source_b',
        'first_name1',
        'first_name2',
        'jaro_winkler_score',
        'gender1',
        'gender2',
        'gender_comparison',
        'is_match'
    ])
    
    print(detailed_view)
    
    # Analyze each record
    print("\n" + "=" * 80)
    print("Detailed Analysis:")
    print("=" * 80)
    
    for row in result.iter_rows(named=True):
        print(f"\nRecord {row['id']}:")
        print(f"  Names: '{row['name_source_a']}' vs '{row['name_source_b']}'")
        print(f"  First Names: '{row['first_name1']}' vs '{row['first_name2']}'")
        print(f"  Jaro-Winkler Score: {row['jaro_winkler_score']:.4f} (threshold: 0.85)")
        print(f"  Genders: {row['gender1']} vs {row['gender2']}")
        print(f"  Gender Comparison: {row['gender_comparison']}")
        print(f"  Match Result: {row['is_match']}")
        
        # Explain why it matched or didn't
        if row['is_match']:
            print(f"  ✓ MATCH: Score >= 0.85 and genders compatible")
        else:
            if row['jaro_winkler_score'] < 0.85:
                print(f"  ✗ NO MATCH: Score too low ({row['jaro_winkler_score']:.4f} < 0.85)")
            elif row['gender_comparison'] == 'N':
                print(f"  ✗ NO MATCH: Gender mismatch detected")
    
    return result


# ==============================================================================
# EXAMPLE 3: Large Dataset with Multiprocessing
# ==============================================================================

def example_large():
    """Demonstrate performance with larger dataset"""
    
    print("\n\n" + "=" * 80)
    print("EXAMPLE 3: Large Dataset with Multiprocessing")
    print("=" * 80)
    
    import time
    
    # Generate larger dataset
    n = 2000
    
    # Create realistic test data with patterns
    first_names = ['John', 'Jane', 'Michael', 'Mary', 'Robert', 'Alice', 
                   'Thomas', 'Jennifer', 'James', 'Elizabeth'] * 200
    last_names = ['Smith', 'Johnson', 'Williams', 'Brown', 'Davis'] * 400
    
    # Create variations for second column
    import random
    random.seed(42)
    
    names1 = [f"{first_names[i]} {last_names[i]}" for i in range(n)]
    
    # Create similar names with some variations
    names2 = []
    for i in range(n):
        if i % 3 == 0:  # 33% with nicknames
            nickname_map = {'John': 'Jon', 'Michael': 'Mike', 'Robert': 'Bob', 
                          'Jennifer': 'Jenny', 'Thomas': 'Tom'}
            first = nickname_map.get(first_names[i], first_names[i])
            names2.append(f"{first} {last_names[i]}")
        elif i % 5 == 0:  # 20% completely different
            names2.append(f"{first_names[(i+100)%n]} {last_names[(i+50)%n]}")
        else:  # Rest identical
            names2.append(names1[i])
    
    df = pl.DataFrame({
        'record_id': range(1, n + 1),
        'system_a': names1,
        'system_b': names2,
        'transaction_value': [random.randint(100, 10000) for _ in range(n)]
    })
    
    print(f"\nProcessing {len(df):,} records...")
    print(f"Sample of input data:")
    print(df.head(10))
    
    # Test WITHOUT multiprocessing
    print("\n" + "-" * 80)
    print("Test 1: Sequential Processing (use_multiprocessing=False)")
    print("-" * 80)
    
    start = time.time()
    result_sequential = compare_names_optimized(
        df.clone(),
        name1_col='system_a',
        name2_col='system_b',
        result_col='is_match',
        use_multiprocessing=False,
        keep_intermediate=False
    )
    time_sequential = time.time() - start
    
    print(f"Completed in {time_sequential:.2f} seconds")
    print(f"Speed: {time_sequential/len(df)*1000:.2f} ms per row")
    print(f"Matches found: {result_sequential['is_match'].sum():,} ({result_sequential['is_match'].mean()*100:.1f}%)")
    
    # Test WITH multiprocessing
    print("\n" + "-" * 80)
    print("Test 2: Parallel Processing (use_multiprocessing=True)")
    print("-" * 80)
    
    start = time.time()
    result_parallel = compare_names_optimized(
        df.clone(),
        name1_col='system_a',
        name2_col='system_b',
        result_col='is_match',
        use_multiprocessing=True,
        chunk_size=500,
        keep_intermediate=False
    )
    time_parallel = time.time() - start
    
    print(f"Completed in {time_parallel:.2f} seconds")
    print(f"Speed: {time_parallel/len(df)*1000:.2f} ms per row")
    print(f"Matches found: {result_parallel['is_match'].sum():,} ({result_parallel['is_match'].mean()*100:.1f}%)")
    
    # Compare
    print("\n" + "=" * 80)
    print("Performance Comparison:")
    print("=" * 80)
    print(f"Sequential: {time_sequential:.2f}s")
    print(f"Parallel:   {time_parallel:.2f}s")
    print(f"Speedup:    {time_sequential/time_parallel:.2f}x")
    
    # Show sample of results
    print("\nSample of matching records:")
    matches = result_parallel.filter(pl.col('is_match') == True).head(10)
    print(matches.select(['record_id', 'system_a', 'system_b', 'transaction_value']))
    
    return result_parallel


# ==============================================================================
# EXAMPLE 4: Real-World Use Case - Data Reconciliation
# ==============================================================================

def example_reconciliation():
    """Real-world example: reconciling customer records from different systems"""
    
    print("\n\n" + "=" * 80)
    print("EXAMPLE 4: Real-World Use Case - Customer Data Reconciliation")
    print("=" * 80)
    
    # Scenario: Matching customer records after a system migration
    df = pl.DataFrame({
        'old_system_id': ['CUST001', 'CUST002', 'CUST003', 'CUST004', 'CUST005'],
        'old_system_name': [
            'Smith, John A.',        # Last, First format
            'DOE, JANE M',           # Uppercase
            'Brown  Robert',         # Extra spaces
            'williams mary elizabeth', # Lowercase, multiple names
            'ANDERSON, JAMES'        # Uppercase
        ],
        'new_system_id': ['NC001', 'NC002', 'NC003', 'NC004', 'NC005'],
        'new_system_name': [
            'John Smith',            # Normal format
            'Jane M. Doe',           # With middle initial
            'Bob Brown',             # Nickname
            'Mary Williams',         # First + Last only
            'Jim Anderson'           # Nickname
        ],
        'old_balance': [1500.00, 2300.50, 890.25, 4500.00, 750.00],
        'new_balance': [1500.00, 2300.50, 890.25, 4500.00, 750.00]
    })
    
    print("\nScenario: Reconciling customer records between old and new systems")
    print("\nInput Data:")
    print(df)
    
    # Run the matching
    result = compare_names_optimized(
        df,
        name1_col='old_system_name',
        name2_col='new_system_name',
        result_col='names_match',
        use_multiprocessing=False,
        keep_intermediate=True
    )
    
    print("\n" + "=" * 80)
    print("Reconciliation Results:")
    print("=" * 80)
    
    # Create reconciliation report
    report = result.select([
        'old_system_id',
        'new_system_id',
        'old_system_name',
        'new_system_name',
        'jaro_winkler_score',
        'names_match',
        'old_balance',
        'new_balance'
    ]).with_columns([
        (pl.col('old_balance') == pl.col('new_balance')).alias('balance_match')
    ])
    
    print(report)
    
    # Summary
    print("\n" + "=" * 80)
    print("Reconciliation Summary:")
    print("=" * 80)
    
    total_records = len(report)
    name_matches = report['names_match'].sum()
    balance_matches = report['balance_match'].sum()
    full_matches = report.filter(
        (pl.col('names_match') == True) & (pl.col('balance_match') == True)
    )
    
    print(f"Total Records: {total_records}")
    print(f"Name Matches: {name_matches} ({name_matches/total_records*100:.1f}%)")
    print(f"Balance Matches: {balance_matches} ({balance_matches/total_records*100:.1f}%)")
    print(f"Full Matches (Name + Balance): {len(full_matches)} ({len(full_matches)/total_records*100:.1f}%)")
    
    # Identify issues
    issues = report.filter(
        (pl.col('names_match') == False) | (pl.col('balance_match') == False)
    )
    
    if len(issues) > 0:
        print(f"\n⚠ {len(issues)} records need manual review:")
        print(issues.select(['old_system_id', 'new_system_id', 'old_system_name', 
                            'new_system_name', 'names_match']))
    else:
        print("\n✓ All records reconciled successfully!")
    
    return result


# ==============================================================================
# MAIN: Run All Examples
# ==============================================================================

if __name__ == "__main__":
    print("\n")
    print("*" * 80)
    print("COMPLETE EXAMPLES: compare_names_optimized() Usage")
    print("*" * 80)
    
    # Run examples
    try:
        example_basic()
        example_detailed()
        example_large()
        example_reconciliation()
        
        print("\n\n" + "*" * 80)
        print("All examples completed successfully!")
        print("*" * 80)
        
        print("\n" + "=" * 80)
        print("QUICK START TEMPLATE:")
        print("=" * 80)
        print("""
from name_matcher_advanced import compare_names_optimized
import polars as pl

# Your DataFrame
df = pl.DataFrame({
    'name1': ['John Smith', 'Jane Doe'],
    'name2': ['Jon Smith', 'Jane Doe']
})

# Run matching
result = compare_names_optimized(
    df,
    name1_col='name1',
    name2_col='name2',
    result_col='is_match',
    use_multiprocessing=True,  # Enable for >500 rows
    keep_intermediate=False     # Set True to see detailed analysis
)

# View results
print(result)
matches = result.filter(pl.col('is_match') == True)
        """)
        
    except ImportError as e:
        print(f"\n⚠ Error: Required libraries not installed")
        print(f"   {e}")
        print("\nPlease install required packages:")
        print("   pip install polars polars-distance gender-guesser nameparser")
    except Exception as e:
        print(f"\n⚠ Error running examples: {e}")
        import traceback
        traceback.print_exc()
