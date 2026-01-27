"""
Optimized batch name comparison using polars dataframes.
This approach vectorizes operations where possible for better performance.
"""

from nameparser import HumanName
import gender_guesser.detector as gender
import polars as pl
import polars_distance as pld
from typing import List, Tuple


class NameMatcher:
    """
    Optimized name matcher for batch operations on polars DataFrames.
    """
    
    def __init__(self):
        self.gd = gender.Detector()
    
    def _reverse_if_comma(self, name: str) -> str:
        """Reverse 'Last, First' format to 'First Last'"""
        if ',' in name:
            parts = name.split(',', 1)
            return f"{parts[1].strip()} {parts[0].strip()}"
        return name
    
    def _standardize(self, name: str) -> str:
        """Standardize name by removing extra spaces and converting to lowercase"""
        return ' '.join(name.split()).lower().strip()
    
    def _parse_name(self, name_std: str) -> Tuple[str, str]:
        """Extract first and last name, return as tuple"""
        parsed = HumanName(name_std)
        return (parsed.first, parsed.last)
    
    def _get_gender(self, first_name: str) -> str:
        """Get gender for a first name"""
        if not first_name:
            return 'unknown'
        return self.gd.get_gender(first_name.capitalize())
    
    def _compare_genders(self, g1: str, g2: str) -> str:
        """
        Compare two genders and return comparison result.
        Returns 'N' if genders are incompatible, 'Y' otherwise
        """
        definite_male = {'male', 'mostly_male'}
        definite_female = {'female', 'mostly_female'}
        
        if (g1 in definite_male and g2 in definite_female) or \
           (g1 in definite_female and g2 in definite_male):
            return 'N'
        return 'Y'
    
    def compare_names_batch(self, df: pl.DataFrame, 
                           name1_col: str = 'name1', 
                           name2_col: str = 'name2',
                           result_col: str = 'is_match') -> pl.DataFrame:
        """
        Compare names in a polars DataFrame with optimal performance.
        
        Args:
            df: Input DataFrame with two name columns
            name1_col: Name of first name column
            name2_col: Name of second name column
            result_col: Name of output boolean column
        
        Returns:
            DataFrame with additional columns for match result and intermediate values
        """
        
        # Step 1: Reverse and standardize names using vectorized operations
        df = df.with_columns([
            # Reverse if comma present (Last, First -> First Last)
            pl.when(pl.col(name1_col).str.contains(','))
            .then(
                # Safely get list items with default empty string
                (pl.col(name1_col).str.split(',').list.get(1, null_on_oob=True).fill_null('').str.strip_chars() + ' ' +
                 pl.col(name1_col).str.split(',').list.get(0, null_on_oob=True).fill_null('').str.strip_chars()).str.strip_chars()
            )
            .otherwise(pl.col(name1_col))
            .alias(f'{name1_col}_reversed'),
            
            pl.when(pl.col(name2_col).str.contains(','))
            .then(
                # Safely get list items with default empty string
                (pl.col(name2_col).str.split(',').list.get(1, null_on_oob=True).fill_null('').str.strip_chars() + ' ' +
                 pl.col(name2_col).str.split(',').list.get(0, null_on_oob=True).fill_null('').str.strip_chars()).str.strip_chars()
            )
            .otherwise(pl.col(name2_col))
            .alias(f'{name2_col}_reversed')
        ])
        
        # Standardize: strip, lowercase, remove extra spaces
        df = df.with_columns([
            pl.col(f'{name1_col}_reversed')
            .str.strip_chars()
            .str.to_lowercase()
            .str.replace_all(r'\s+', ' ')
            .alias(f'{name1_col}_std'),
            
            pl.col(f'{name2_col}_reversed')
            .str.strip_chars()
            .str.to_lowercase()
            .str.replace_all(r'\s+', ' ')
            .alias(f'{name2_col}_std')
        ])
        
        # Step 2: Calculate Jaro-Winkler similarity (vectorized)
        # polars_distance returns distance, so we subtract from 1 to get similarity
        df = df.with_columns([
            (1 - pld.col(f'{name1_col}_std').dist_str.jaro_winkler(f'{name2_col}_std'))
            .alias('jaro_winkler_score')
        ])
        
        # Step 3: Parse names and extract first names (requires iteration)
        # This is the bottleneck - nameparser doesn't have vectorized operations
        names1_parsed = [self._parse_name(name) for name in df[f'{name1_col}_std'].to_list()]
        names2_parsed = [self._parse_name(name) for name in df[f'{name2_col}_std'].to_list()]
        
        first_names1 = [p[0] for p in names1_parsed]
        first_names2 = [p[0] for p in names2_parsed]
        
        df = df.with_columns([
            pl.Series('first_name1', first_names1),
            pl.Series('first_name2', first_names2)
        ])
        
        # Step 4: Get genders (requires iteration due to gender_guesser API)
        genders1 = [self._get_gender(fn) for fn in first_names1]
        genders2 = [self._get_gender(fn) for fn in first_names2]
        
        df = df.with_columns([
            pl.Series('gender1', genders1),
            pl.Series('gender2', genders2)
        ])
        
        # Step 5: Compare genders (requires iteration for custom logic)
        gender_comparisons = [
            self._compare_genders(g1, g2) 
            for g1, g2 in zip(genders1, genders2)
        ]
        
        df = df.with_columns([
            pl.Series('gender_comparison', gender_comparisons)
        ])
        
        # Step 6: Apply filter criteria (vectorized)
        df = df.with_columns([
            (
                (pl.col('jaro_winkler_score') >= 0.85) & 
                (pl.col('gender_comparison') != 'N')
            ).alias(result_col)
        ])
        
        return df


def compare_names_parallel(df: pl.DataFrame, 
                          name1_col: str = 'name1',
                          name2_col: str = 'name2',
                          result_col: str = 'is_match',
                          keep_intermediate: bool = False) -> pl.DataFrame:
    """
    Convenience function for parallel name comparison.
    
    Args:
        df: Input DataFrame
        name1_col: First name column
        name2_col: Second name column  
        result_col: Output boolean column name
        keep_intermediate: If True, keep intermediate columns for debugging
    
    Returns:
        DataFrame with match results
    """
    matcher = NameMatcher()
    result_df = matcher.compare_names_batch(df, name1_col, name2_col, result_col)
    
    if not keep_intermediate:
        # Keep only original columns plus result
        cols_to_keep = df.columns + [result_col]
        result_df = result_df.select(cols_to_keep)
    
    return result_df


# Example usage and performance demonstration
if __name__ == "__main__":
    import time
    
    # Create sample data
    sample_data = {
        'id': range(1, 11),
        'name1': [
            'John Smith',
            'Smith, Jane',
            'Michael Johnson',
            'Williams, Mary',
            'Robert Brown',
            'Alice Cooper',
            'Davis, Thomas',
            'Jennifer Wilson',
            'Anderson, James',
            'Elizabeth Taylor'
        ],
        'name2': [
            'Jon Smith',
            'Jane Smith',
            'Mike Johnson',
            'Maria Williams',
            'Bob Brown',
            'Bob Marley',
            'Tom Davis',
            'Jenny Wilson',
            'Jim Anderson',
            'Liz Taylor'
        ]
    }
    
    df = pl.DataFrame(sample_data)
    
    print("Original DataFrame:")
    print(df)
    print("\n" + "="*80 + "\n")
    
    # Time the batch operation
    start = time.time()
    result_df = compare_names_parallel(
        df, 
        name1_col='name1', 
        name2_col='name2',
        keep_intermediate=False
    )
    elapsed = time.time() - start
    
    print("Results (optimized batch processing):")
    print(result_df)
    print(f"\nProcessed {len(df)} rows in {elapsed:.4f} seconds")
    print(f"Average time per row: {elapsed/len(df)*1000:.2f} ms")
    
    print("\n" + "="*80 + "\n")
    
    # Show detailed results with intermediate columns
    print("Detailed results with intermediate columns:")
    detailed_df = compare_names_parallel(
        df,
        name1_col='name1',
        name2_col='name2', 
        keep_intermediate=True
    )
    
    # Select relevant columns for display
    display_cols = [
        'id', 'name1', 'name2', 'first_name1', 'first_name2',
        'jaro_winkler_score', 'gender1', 'gender2', 
        'gender_comparison', 'is_match'
    ]
    print(detailed_df.select(display_cols))
    
    print("\n" + "="*80 + "\n")
    
    # Performance tips
    print("PERFORMANCE TIPS:")
    print("-" * 80)
    print("1. Batch processing: Process large DataFrames in one call, not row-by-row")
    print("2. Vectorized operations: Polars string methods are used where possible")
    print("3. Filter early: Apply filters before expensive operations when possible")
    print("4. Lazy evaluation: Use .lazy() for query optimization on large datasets")
    print("5. Parallel execution: Polars automatically parallelizes many operations")
    print("\nBottlenecks:")
    print("- nameparser: No vectorized API, requires iteration")
    print("- gender_guesser: No vectorized API, requires iteration")
    print("\nFor very large datasets (millions of rows), consider:")
    print("- Pre-computing name parses and caching results")
    print("- Using multiprocessing.Pool for name parsing")
    print("- Batching into chunks if memory is constrained")
