import polars as pl
import polars_distance as pld
from collections import defaultdict
from rapidfuzz.distance import JaroWinkler


def weighted_mirror_me_batch_vectorized(df, col1, col2, m=2, return_func=lambda x, y: (x + y) / 2):
    """
    Fully vectorized batch processing - OPTIMAL for Polars DataFrames.
    
    This processes ALL string pairs at once using vectorized operations.
    Much faster than row-by-row iteration for large datasets.
    
    Args:
        df: Polars DataFrame with string columns to compare
        col1: Name of first string column
        col2: Name of second string column  
        m: Power parameter for weighting (default: 2)
        return_func: Function to combine max_a and max_b (default: average)
    
    Returns:
        Polars DataFrame with added 'similarity' column
    """
    # Add row index for tracking
    df_indexed = df.with_row_index("__row_id")
    
    # Explode both columns into tokens with row tracking
    df_tokens_a = (df_indexed
                   .select([
                       pl.col("__row_id"),
                       pl.col(col1).str.split(" ").alias("tokens_a"),
                       pl.col(col1).str.len_chars().alias("len_s1"),
                   ])
                   .filter(pl.col("tokens_a").list.len() > 0)
                   .explode("tokens_a")
                   .filter(pl.col("tokens_a") != "")
                   .unique(subset=["__row_id", "tokens_a"])
                   .with_columns([
                       pl.col("tokens_a").str.len_chars().alias("token_a_len")
                   ]))
    
    df_tokens_b = (df_indexed
                   .select([
                       pl.col("__row_id"),
                       pl.col(col2).str.split(" ").alias("tokens_b"),
                       pl.col(col2).str.len_chars().alias("len_s2"),
                   ])
                   .filter(pl.col("tokens_b").list.len() > 0)
                   .explode("tokens_b")
                   .filter(pl.col("tokens_b") != "")
                   .unique(subset=["__row_id", "tokens_b"])
                   .with_columns([
                       pl.col("tokens_b").str.len_chars().alias("token_b_len")
                   ]))
    
    # Count unique tokens per row
    token_counts_a = df_tokens_a.group_by("__row_id").agg([
        pl.col("tokens_a").n_unique().alias("n_tokens_a"),
        pl.col("len_s1").first()
    ])
    
    token_counts_b = df_tokens_b.group_by("__row_id").agg([
        pl.col("tokens_b").n_unique().alias("n_tokens_b"),
        pl.col("len_s2").first()
    ])
    
    # Cross join tokens within each row
    df_pairs = (df_tokens_a
                .join(df_tokens_b, on="__row_id", how="inner")
                .with_columns([
                    (1 - pld.col("tokens_a").dist_str.jaro_winkler("tokens_b")).alias("me_similarity")
                ]))
    
    # Direction A->B: For each token_a, find max similarity with any token_b
    df_max_a = (df_pairs
                .group_by(["__row_id", "tokens_a", "token_a_len", "len_s1"])
                .agg([
                    pl.col("me_similarity").max().alias("max_sim_a")
                ])
                .join(token_counts_a, on="__row_id")
                .with_columns([
                    ((pl.col("token_a_len") / (pl.col("len_s1") - pl.col("n_tokens_a") + 1)) 
                     * pl.col("max_sim_a").pow(m)).alias("weighted_term_a")
                ])
                .group_by("__row_id")
                .agg([
                    pl.col("weighted_term_a").sum().alias("sum_max_a")
                ])
                .with_columns([
                    pl.col("sum_max_a").pow(1/m).alias("max_a")
                ]))
    
    # Direction B->A: For each token_b, find max similarity with any token_a
    df_max_b = (df_pairs
                .group_by(["__row_id", "tokens_b", "token_b_len", "len_s2"])
                .agg([
                    pl.col("me_similarity").max().alias("max_sim_b")
                ])
                .join(token_counts_b, on="__row_id")
                .with_columns([
                    ((pl.col("token_b_len") / (pl.col("len_s2") - pl.col("n_tokens_b") + 1)) 
                     * pl.col("max_sim_b").pow(m)).alias("weighted_term_b")
                ])
                .group_by("__row_id")
                .agg([
                    pl.col("weighted_term_b").sum().alias("sum_max_b")
                ])
                .with_columns([
                    pl.col("sum_max_b").pow(1/m).alias("max_b")
                ]))
    
    # Combine both directions
    df_result = (df_indexed
                 .join(df_max_a, on="__row_id", how="left")
                 .join(df_max_b, on="__row_id", how="left")
                 .with_columns([
                     pl.when(pl.col("max_a").is_null() | pl.col("max_b").is_null())
                     .then(0.0)
                     .otherwise((pl.col("max_a") + pl.col("max_b")) / 2)  # Default return_func
                     .alias("me_similarity")
                 ])
                 .drop("__row_id")
                 .select(df.columns + ["me_similarity"]))
    
    return df_result