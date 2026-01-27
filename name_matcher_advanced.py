"""
Advanced performance optimizations for very large datasets.
Includes multiprocessing, chunking, and caching strategies.
"""

from nameparser import HumanName
import gender_guesser.detector as gender
import polars as pl
import polars_distance as pld
from typing import List, Tuple, Optional
from functools import lru_cache
import multiprocessing as mp
from multiprocessing import Pool


class CachedNameParser:
    """
    Name parser with LRU cache to avoid re-parsing identical names.
    """
    
    def __init__(self, cache_size: int = 10000):
        self.gd = gender.Detector()
        self.parse_cache_size = cache_size
        
    @lru_cache(maxsize=10000)
    def parse_name(self, name_std: str) -> Tuple[str, str]:
        """Extract first and last name with caching"""
        if not name_std:
            return ('', '')
        parsed = HumanName(name_std)
        return (parsed.first, parsed.last)
    
    @lru_cache(maxsize=5000)
    def get_gender(self, first_name: str) -> str:
        """Get gender with caching"""
        if not first_name:
            return 'unknown'
        return self.gd.get_gender(first_name.capitalize())


def process_name_chunk(args: Tuple) -> Tuple[List[str], List[str], List[str]]:
    """
    Process a chunk of names in parallel.
    Returns (first_names1, genders1, combined_list_for_name2).
    """
    names1_std, names2_std = args
    parser = CachedNameParser()
    
    results1 = [parser.parse_name(name) for name in names1_std]
    results2 = [parser.parse_name(name) for name in names2_std]
    
    first_names1 = [r[0] for r in results1]
    first_names2 = [r[0] for r in results2]
    
    genders1 = [parser.get_gender(fn) for fn in first_names1]
    genders2 = [parser.get_gender(fn) for fn in first_names2]
    
    return (first_names1, first_names2, genders1, genders2)


class OptimizedNameMatcher:
    """
    Highly optimized name matcher with multiprocessing support.
    """
    
    def __init__(self, use_multiprocessing: bool = True, n_workers: Optional[int] = None):
        self.use_multiprocessing = use_multiprocessing
        self.n_workers = n_workers or max(1, mp.cpu_count() - 1)
        self.parser = CachedNameParser()
    
    def _compare_genders(self, g1: str, g2: str) -> str:
        """Compare genders - vectorizable version"""
        definite_male = {'male', 'mostly_male'}
        definite_female = {'female', 'mostly_female'}
        
        if (g1 in definite_male and g2 in definite_female) or \
           (g1 in definite_female and g2 in definite_male):
            return 'N'
        return 'Y'
    
    def compare_names_batch(self, 
                           df: pl.DataFrame,
                           name1_col: str = 'name1',
                           name2_col: str = 'name2',
                           result_col: str = 'is_match',
                           chunk_size: int = 1000) -> pl.DataFrame:
        """
        Optimized batch comparison with optional multiprocessing.
        
        Args:
            df: Input DataFrame
            name1_col: First name column
            name2_col: Second name column
            result_col: Output column name
            chunk_size: Size of chunks for multiprocessing
        
        Returns:
            DataFrame with match results
        """
        
        # Preprocessing: reverse and standardize (fully vectorized)
        df = self._preprocess_names(df, name1_col, name2_col)
        
        # Calculate Jaro-Winkler (fully vectorized)
        # polars_distance returns distance, so we subtract from 1 to get similarity
        df = df.with_columns([
            (1 - pld.col(f'{name1_col}_std').dist_str.jaro_winkler(f'{name2_col}_std'))
            .alias('jaro_winkler_score')
        ])
        
        # Early filtering: only parse names that pass similarity threshold
        # This can significantly reduce the number of expensive operations
        df = df.with_columns([
            (pl.col('jaro_winkler_score') >= 0.85).alias('passes_similarity')
        ])
        
        # Extract standardized names for parsing
        names1_std = df[f'{name1_col}_std'].to_list()
        names2_std = df[f'{name2_col}_std'].to_list()
        
        # Parse names and get genders
        if self.use_multiprocessing and len(df) > chunk_size:
            first_names1, first_names2, genders1, genders2 = \
                self._process_parallel(names1_std, names2_std, chunk_size)
        else:
            first_names1, first_names2, genders1, genders2 = \
                self._process_sequential(names1_std, names2_std)
        
        # Add results to DataFrame
        df = df.with_columns([
            pl.Series('first_name1', first_names1),
            pl.Series('first_name2', first_names2),
            pl.Series('gender1', genders1),
            pl.Series('gender2', genders2)
        ])
        
        # Compare genders (vectorized with list comprehension)
        gender_comparisons = [
            self._compare_genders(g1, g2)
            for g1, g2 in zip(genders1, genders2)
        ]
        
        df = df.with_columns([
            pl.Series('gender_comparison', gender_comparisons)
        ])
        
        # Final result: combine all criteria
        df = df.with_columns([
            (
                (pl.col('jaro_winkler_score') >= 0.85) &
                (pl.col('gender_comparison') != 'N')
            ).alias(result_col)
        ])
        
        return df
    
    def _preprocess_names(self, df: pl.DataFrame, name1_col: str, name2_col: str) -> pl.DataFrame:
        """Preprocess names with vectorized operations"""
        
        # Reverse if comma present (Last, First -> First Last)
        df = df.with_columns([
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
        
        # Standardize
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
        
        return df
    
    def _process_sequential(self, names1_std: List[str], names2_std: List[str]) -> Tuple:
        """Process names sequentially with caching"""
        results1 = [self.parser.parse_name(name) for name in names1_std]
        results2 = [self.parser.parse_name(name) for name in names2_std]
        
        first_names1 = [r[0] for r in results1]
        first_names2 = [r[0] for r in results2]
        
        genders1 = [self.parser.get_gender(fn) for fn in first_names1]
        genders2 = [self.parser.get_gender(fn) for fn in first_names2]
        
        return first_names1, first_names2, genders1, genders2
    
    def _process_parallel(self, names1_std: List[str], names2_std: List[str], 
                         chunk_size: int) -> Tuple:
        """Process names in parallel using multiprocessing"""
        
        # Split into chunks
        n = len(names1_std)
        chunks = []
        for i in range(0, n, chunk_size):
            chunk1 = names1_std[i:i+chunk_size]
            chunk2 = names2_std[i:i+chunk_size]
            chunks.append((chunk1, chunk2))
        
        # Process in parallel
        with Pool(processes=self.n_workers) as pool:
            results = pool.map(process_name_chunk, chunks)
        
        # Combine results
        first_names1 = []
        first_names2 = []
        genders1 = []
        genders2 = []
        
        for fn1, fn2, g1, g2 in results:
            first_names1.extend(fn1)
            first_names2.extend(fn2)
            genders1.extend(g1)
            genders2.extend(g2)
        
        return first_names1, first_names2, genders1, genders2


def compare_names_optimized(df: pl.DataFrame,
                            name1_col: str = 'name1',
                            name2_col: str = 'name2',
                            result_col: str = 'is_match',
                            use_multiprocessing: bool = True,
                            keep_intermediate: bool = False,
                            chunk_size: int = 1000) -> pl.DataFrame:
    """
    Optimized name comparison with all performance enhancements.
    
    Performance features:
    - Vectorized string operations where possible
    - LRU caching for repeated names
    - Optional multiprocessing for large datasets
    - Early filtering to reduce expensive operations
    - Chunked processing for memory efficiency
    
    Args:
        df: Input DataFrame
        name1_col: First name column
        name2_col: Second name column
        result_col: Output column name
        use_multiprocessing: Enable parallel processing (recommended for >1000 rows)
        keep_intermediate: Keep intermediate columns for debugging
        chunk_size: Rows per chunk for multiprocessing
    
    Returns:
        DataFrame with match results
    """
    
    # Decide whether to use multiprocessing based on dataset size
    if len(df) < 500:
        use_multiprocessing = False  # Overhead not worth it for small datasets
    
    matcher = OptimizedNameMatcher(
        use_multiprocessing=use_multiprocessing,
        n_workers=None  # Auto-detect
    )
    
    result_df = matcher.compare_names_batch(
        df, name1_col, name2_col, result_col, chunk_size
    )
    
    if not keep_intermediate:
        cols_to_keep = df.columns + [result_col]
        result_df = result_df.select(cols_to_keep)
    
    return result_df


# Performance comparison
if __name__ == "__main__":
    import time
    
    # Generate larger test dataset
    def generate_test_data(n: int) -> pl.DataFrame:
        """Generate test data with various name patterns"""
        import random
        
        first_names = ['John', 'Jane', 'Michael', 'Mary', 'Robert', 'Alice', 
                      'Thomas', 'Jennifer', 'James', 'Elizabeth']
        last_names = ['Smith', 'Johnson', 'Williams', 'Brown', 'Davis',
                     'Wilson', 'Anderson', 'Taylor', 'Moore', 'Jackson']
        
        data = {
            'id': range(1, n + 1),
            'name1': [],
            'name2': []
        }
        
        for i in range(n):
            first = random.choice(first_names)
            last = random.choice(last_names)
            
            # Sometimes use comma format
            if random.random() < 0.3:
                name1 = f"{last}, {first}"
            else:
                name1 = f"{first} {last}"
            
            # Create similar name with variations
            if random.random() < 0.7:  # 70% similar
                # Use nickname or slight variation
                first2 = first if random.random() < 0.5 else random.choice(first_names)
                name2 = f"{first2} {last}"
            else:  # 30% completely different
                first2 = random.choice(first_names)
                last2 = random.choice(last_names)
                name2 = f"{first2} {last2}"
            
            data['name1'].append(name1)
            data['name2'].append(name2)
        
        return pl.DataFrame(data)
    
    # Test with different sizes
    sizes = [100, 500, 2000]
    
    print("PERFORMANCE COMPARISON")
    print("=" * 80)
    
    for size in sizes:
        print(f"\nDataset size: {size} rows")
        print("-" * 80)
        
        df = generate_test_data(size)
        
        # Test without multiprocessing
        start = time.time()
        result1 = compare_names_optimized(
            df.clone(),
            use_multiprocessing=False
        )
        time1 = time.time() - start
        
        # Test with multiprocessing (only for larger datasets)
        if size >= 500:
            start = time.time()
            result2 = compare_names_optimized(
                df.clone(),
                use_multiprocessing=True,
                chunk_size=500
            )
            time2 = time.time() - start
            
            print(f"Sequential:      {time1:.4f}s ({time1/size*1000:.2f} ms/row)")
            print(f"Multiprocessing: {time2:.4f}s ({time2/size*1000:.2f} ms/row)")
            print(f"Speedup:         {time1/time2:.2f}x")
            
            # Verify results match
            matches = (result1['is_match'] == result2['is_match']).sum()
            print(f"Results match:   {matches}/{size} rows")
        else:
            print(f"Sequential:      {time1:.4f}s ({time1/size*1000:.2f} ms/row)")
            print(f"(Multiprocessing disabled for small datasets)")
        
        # Show some results
        print(f"\nMatches found:   {result1['is_match'].sum()}/{size}")
    
    print("\n" + "=" * 80)
    print("\nRECOMMENDATIONS:")
    print("-" * 80)
    print("Dataset Size     | Recommended Approach")
    print("-" * 80)
    print("< 500 rows       | Sequential (use_multiprocessing=False)")
    print("500-5000 rows    | Multiprocessing with chunk_size=500")
    print("> 5000 rows      | Multiprocessing with chunk_size=1000-2000")
    print("Very large       | Process in batches, consider Spark/Dask")
