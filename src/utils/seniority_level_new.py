import pandas as pd
import numpy as np
import re
import os
from typing import List, Dict
from sentence_transformers import SentenceTransformer, util
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", None)

# Abbreviations are now loaded from CSV file in main() function.

# Noise tokens are now loaded from CSV file in main() function.

# Replacement rules for multi-token patterns that should collapse into one phrase.
# Note: '&' is replaced with 'and' before pattern matching, so 'r&d' becomes ('r', 'and', 'd').
SPECIAL_TOKEN_PATTERNS = {
    ('r', 'and', 'd'): 'research and development',
    ('m', 'and', 'a'): 'mergers and acquisitions',
    ('fp', 'and', 'a'): 'financial planning and analysis',
    ('e', 'commerce'): 'ecommerce',
}

# Keywords for seniority detection are now loaded from CSV file in main() function.


def merge_special_tokens(tokens: List[str]) -> List[str]:
    """Collapse special token patterns into a single, meaningful phrase."""
    merged: List[str] = []
    i = 0
    while i < len(tokens):
        matched = False
        for pattern, replacement in SPECIAL_TOKEN_PATTERNS.items():
            length = len(pattern)
            if tokens[i:i + length] == list(pattern):
                merged.append(replacement)
                i += length
                matched = True
                break
        if matched:
            continue
        merged.append(tokens[i])
        i += 1
    return merged


def normalize_title(raw_title: str, abbreviations: dict, noise_tokens: set) -> str:
    """
    Normalize a single job title using advanced preprocessing.
    - Lowercase, remove punctuation (but preserve '&' for abbreviation matching).
    - Expand abbreviations token-by-token (including those with '&' like 'm&a').
    - Replace remaining '&' with 'and' for special token pattern matching.
    - Collapse extra whitespace.
    """
    if not isinstance(raw_title, str):
        return ''
    text = raw_title.lower()
    # Preprocess: normalize "m & a" -> "m&a", "r & d" -> "r&d", "fp & a" -> "fp&a"
    # Match pattern: short word (1-2 chars), optional spaces, &, optional spaces, short word (1-2 chars)
    text = re.sub(r'\b(\w{1,2})\s*&\s*(\w{1,2})\b', r'\1&\2', text)
    # Remove punctuation but preserve '&' so abbreviations like 'm&a' can be matched.
    text = re.sub(r'[^\w\s&]', ' ', text)
    tokens: List[str] = []
    for token in text.split():
        if token in noise_tokens:
            continue
        # Check if token matches an abbreviation (including those with '&' like 'm&a').
        expanded = abbreviations.get(token, token)
        # If abbreviation was found, split it into words. Otherwise keep the token.
        if expanded != token:
            tokens.extend(expanded.split())
        else:
            # Token wasn't expanded. Replace '&' with 'and' for special pattern matching.
            tokens.append(token.replace('&', ' and '))
    
    # Flatten tokens that contain spaces (from '&' replacement).
    flattened_tokens = []
    for token in tokens:
        flattened_tokens.extend(token.split())
    
    tokens = merge_special_tokens(flattened_tokens)
    normalized = ' '.join(tokens)
    normalized = re.sub(r'\s+', ' ', normalized).strip()
    return normalized


# Keyword scoring
def get_keyword_score(
    title: str,
    keywords_seniority: dict,
    abbreviations: dict,
    noise_tokens: set
) -> tuple[float, str | None, str | None]:
    # Use the advanced normalization function for better preprocessing.
    title_clean = normalize_title(title, abbreviations, noise_tokens)
    matched_keywords = [
        (kw, score)
        for kw, score in keywords_seniority.items()
        if re.search(rf'\b{re.escape(kw)}\b', title_clean)
    ]

    if matched_keywords:
        # Primary keywords are our strongest signal, so we surface their average score to capture blended titles.
        avg_score = float(np.mean([score for _, score in matched_keywords]))
        keyword_list = sorted({kw for kw, _ in matched_keywords})
        return avg_score, "primary", keyword_list

    # No keyword signal detected.
    return np.nan, None, None


# Cosine similarity / taxonomy scoring
def get_taxonomy_score(title_embedding, taxonomy_titles, taxonomy_embeddings,
                       taxonomy_seniority, taxonomy_departments) -> tuple[float, str | None, str | None]:
    """
    This function finds the best matching taxonomy title and returns its seniority score, title, and department.
    Uses only the single best match (highest cosine similarity).
    """
    cos_scores = util.cos_sim(title_embedding, taxonomy_embeddings)[0]
    
    # Find the index of the best matching title (highest similarity).
    best_match_idx = int(cos_scores.argmax().item())
    best_match_title = taxonomy_titles[best_match_idx]
    department = taxonomy_departments.get(best_match_title, None)
    
    # Get the seniority score for the best matching title.
    seniority = taxonomy_seniority.get(best_match_title, np.nan)
    seniority_score = float(seniority) if not np.isnan(seniority) else np.nan
    
    return seniority_score, best_match_title, department


# Main processing
def process_roles(roles: pd.Series, model, taxonomy_titles, taxonomy_embeddings,
                  keywords_seniority, taxonomy_seniority, taxonomy_departments, abbreviations: dict, noise_tokens: set) -> pd.DataFrame:
    """
    Process job titles to predict seniority and department.
    Logic:
    1. If keyword match exists: use max(keyword_score, taxonomy_score)
    2. If no keyword match: use only taxonomy_score
    """
    data = []
    for title in roles:
        # Handle missing or empty titles explicitly: mark as unfilled (-1) and skip heavy inference.
        if pd.isna(title) or not str(title).strip():
            data.append({
                "job_title": title,
                "standardized_job_title": None,
                "department": None,
                "predicted_seniority": -1.0
            })
            continue

        # Use advanced normalization for better preprocessing.
        title_clean = normalize_title(title, abbreviations, noise_tokens)
        if not title_clean:
            data.append({
                "job_title": title,
                "standardized_job_title": None,
                "department": None,
                "predicted_seniority": -1.0
            })
            continue
        
        # Encode the normalized title using the embedding model.
        title_embedding = model.encode(title_clean, convert_to_tensor=True, normalize_embeddings=True)

        # Check for direct keyword matches only (no semantic keyword matching).
        kw_score, kw_source, keyword_value = get_keyword_score(title, keywords_seniority, abbreviations, noise_tokens)
        keyword_similarity = np.nan  # Not used for direct keyword matches.

        # Get taxonomy score along with best matching title and department.
        taxonomy_score, taxonomy_title, department = get_taxonomy_score(
            title_embedding, 
            taxonomy_titles, 
            taxonomy_embeddings,
            taxonomy_seniority,
            taxonomy_departments
        )

        # Determine final seniority score:
        # 1. If keyword match exists: use max(keyword_score, taxonomy_score)
        # 2. If no keyword match: use only taxonomy_score
        if kw_source is not None:
            # Keyword match found: use maximum of keyword and taxonomy scores.
            combined_candidates = [
                score for score in (kw_score, taxonomy_score) if not np.isnan(score)
            ]
            predicted_seniority = max(combined_candidates) if combined_candidates else np.nan
        else:
            # No keyword match: use only taxonomy score.
            predicted_seniority = taxonomy_score if not np.isnan(taxonomy_score) else np.nan

        data.append({
            "job_title": title,
            "standardized_job_title": taxonomy_title,
            "department": department,
            "predicted_seniority": predicted_seniority
        })
    return pd.DataFrame(data)


# Main function
def main():
    # Load all CSV files at the beginning for easy configuration in Keboola.
    # Input files
    dataset_path = "data/in/employee.csv"
    
    # Taxonomy file and others
    taxonomy_path = "data/out/standardized_job_titles_preprocessed.csv"
    keywords_path = "data/in/keywords_seniority.csv"
    abbreviations_path = "data/in/abbreviations.csv"
    noise_tokens_path = "data/in/noise_tokens.csv"
    
    # Read all CSV files
    print("Loading CSV files...")
    df_employee = pd.read_csv(dataset_path)
    df_taxonomy = pd.read_csv(taxonomy_path)
    df_keywords = pd.read_csv(keywords_path)
    df_abbreviations = pd.read_csv(abbreviations_path)
    df_noise_tokens = pd.read_csv(noise_tokens_path)
    
    employee_titles = df_employee["job_title"].fillna("")
    
    # Create dictionaries and sets for quick lookup
    # Abbreviations: abbreviation -> expansion
    abbreviations = dict(zip(df_abbreviations["abbreviation"], df_abbreviations["expansion"]))
    
    # Keywords: keyword -> seniority
    keywords_seniority = dict(zip(df_keywords["keyword"], df_keywords["seniority"]))
    
    # Noise tokens: set of tokens to remove
    noise_tokens = set(df_noise_tokens["token"].tolist())
    
    # Taxonomy: title -> seniority, title -> department
    taxonomy_titles_list = df_taxonomy["standardized_job_title"].tolist()
    taxonomy_seniority = dict(zip(df_taxonomy["standardized_job_title"], df_taxonomy["seniority"]))
    taxonomy_departments = dict(zip(df_taxonomy["standardized_job_title"], df_taxonomy["department"]))

    # Initialize the larger, better embedding model.
    print("Loading embedding model: intfloat/multilingual-e5-large")
    model = SentenceTransformer("intfloat/multilingual-e5-large")
    
    # Normalize taxonomy titles before encoding for consistency.
    normalized_taxonomy_titles = [normalize_title(title, abbreviations, noise_tokens) for title in taxonomy_titles_list]
    taxonomy_embeddings_tensor = model.encode(
        normalized_taxonomy_titles, 
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    # Ensure output directory exists so downstream tooling can pick up the artifacts.
    os.makedirs("data/out", exist_ok=True)

    # Process employees from the HR snapshot.
    print("Processing employee titles...")
    employee_scores = process_roles(
        employee_titles, 
        model, 
        taxonomy_titles_list, 
        taxonomy_embeddings_tensor,
        keywords_seniority,
        taxonomy_seniority,
        taxonomy_departments,
        abbreviations,
        noise_tokens
    )

    # Create output dataframe with only the required columns.
    output_columns = ["contact_id", "job_title", "standardized_job_title", "department", "predicted_seniority"]
    employee_output = pd.DataFrame({
        "contact_id": df_employee["contact_id"],
        "job_title": df_employee["job_title"],
        "standardized_job_title": employee_scores["standardized_job_title"],
        "department": employee_scores["department"],
        "predicted_seniority": employee_scores["predicted_seniority"]
    })
    employee_sorted = employee_output.sort_values(by="predicted_seniority", ascending=False)

    print("\nTop-10 employees by predicted_seniority:")
    print(employee_sorted.head(10))

    # Export only the selected columns.
    employee_sorted.to_csv("data/out/employee_predicted_newww.csv", index=False)


if __name__ == "__main__":
    main()
