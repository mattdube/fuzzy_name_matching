"""
Name matching function using gender_guesser, nameparser, and polars distance.
"""

from nameparser import HumanName
import gender_guesser.detector as gender
import polars as pl
import polars_distance as pld


def compare_names(name1: str, name2: str) -> bool:
    """
    Compare two name strings and determine if they match based on similarity and gender.
    
    Args:
        name1: First name string to compare
        name2: Second name string to compare
    
    Returns:
        bool: True if names match criteria (Jaro-Winkler >= 0.85 and gender comparison != 'N'),
              False otherwise
    
    Process:
        1. Reverse names if they contain a comma (Last, First -> First Last)
        2. Standardize the strings (remove extra spaces, lowercase)
        3. Extract first and last names using nameparser
        4. Calculate Jaro-Winkler similarity on standardized full names
        5. Compare genders of first names
        6. Return True if Jaro-Winkler >= 0.85 AND gender comparison != 'N'
    """
    
    # Initialize gender detector
    gd = gender.Detector()
    
    # Step 1: Reverse names if they contain a comma
    def reverse_if_comma(name: str) -> str:
        """Reverse 'Last, First' format to 'First Last'"""
        if ',' in name:
            parts = name.split(',', 1)
            return f"{parts[1].strip()} {parts[0].strip()}"
        return name
    
    name1_reversed = reverse_if_comma(name1)
    name2_reversed = reverse_if_comma(name2)
    
    # Step 2: Standardize strings (remove extra spaces, convert to lowercase)
    def standardize(name: str) -> str:
        """Standardize name by removing extra spaces and converting to lowercase"""
        return ' '.join(name.split()).lower().strip()
    
    name1_std = standardize(name1_reversed)
    name2_std = standardize(name2_reversed)
    
    # Handle empty names
    if not name1_std or not name2_std:
        return False
    
    # Step 3: Extract first and last names using nameparser
    parsed_name1 = HumanName(name1_std)
    parsed_name2 = HumanName(name2_std)
    
    first_name1 = parsed_name1.first
    first_name2 = parsed_name2.first
    
    # Handle cases where first names couldn't be extracted
    if not first_name1 or not first_name2:
        return False
    
    # Step 4: Calculate Jaro-Winkler similarity on standardized full names
    # Create a polars dataframe to use the polars_distance function
    df = pl.DataFrame({
        'name1': [name1_std],
        'name2': [name2_std]
    })
    
    # Calculate Jaro-Winkler similarity (polars_distance returns distance, so subtract from 1)
    jaro_winkler_score = df.select(
        (1 - pld.col('name1').dist_str.jaro_winkler('name2')).alias('similarity')
    )['similarity'][0]
    
    # Step 5: Get gender for each first name and compare
    gender1 = gd.get_gender(first_name1.capitalize())
    gender2 = gd.get_gender(first_name2.capitalize())
    
    # Compare genders
    # 'N' means gender could not be determined or names don't match genders
    def compare_genders(g1: str, g2: str) -> str:
        """
        Compare two genders and return comparison result.
        Returns 'N' if genders are incompatible (one is male, other is female)
        Returns 'Y' if genders match or are ambiguous/unknown
        """
        # Possible values: 'male', 'female', 'mostly_male', 'mostly_female', 'andy' (androgynous), 'unknown'
        
        definite_male = {'male', 'mostly_male'}
        definite_female = {'female', 'mostly_female'}
        
        # If one is definitely male and the other is definitely female, return 'N'
        if (g1 in definite_male and g2 in definite_female) or \
           (g1 in definite_female and g2 in definite_male):
            return 'N'
        
        # Otherwise, genders are compatible (same, unknown, or androgynous)
        return 'Y'
    
    gender_comparison = compare_genders(gender1, gender2)
    
    # Step 6: Apply filter criteria
    # Return True if Jaro-Winkler >= 0.85 AND gender comparison != 'N'
    return jaro_winkler_score >= 0.85 and gender_comparison != 'N'


# Example usage and test cases
if __name__ == "__main__":
    # Test cases
    test_cases = [
        ("John Smith", "Jon Smith", True),  # Similar names, same gender
        ("Smith, John", "John Smith", True),  # Comma-reversed format
        ("Jane Doe", "John Doe", False),  # Different genders
        ("Michael Johnson", "Mike Johnson", True),  # Nickname match
        ("Mary Williams", "Maria Williams", True),  # Similar female names
        ("Robert Brown", "Bob Brown", True),  # Common nickname
        ("Alice Cooper", "Bob Marley", False),  # Completely different names
    ]
    
    print("Testing name comparison function:\n")
    for name1, name2, expected in test_cases:
        result = compare_names(name1, name2)
        status = "✓" if result == expected else "✗"
        print(f"{status} compare_names('{name1}', '{name2}') = {result} (expected {expected})")
