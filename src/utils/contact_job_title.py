import argparse
import re
from typing import Dict, List

import pandas as pd
from bertopic import BERTopic
from langdetect import DetectorFactory, LangDetectException, detect
from sentence_transformers import SentenceTransformer

# Map of common abbreviations to their expanded form. Extend as new cases appear.
ABBREVIATIONS = {
    'vp': 'vice president',
    'svp': 'senior vice president',
    'avp': 'assistant vice president',
    'evp': 'executive vice president',
    'cto': 'chief technology officer',
    'ceo': 'chief executive officer',
    'cfo': 'chief financial officer',
    'coo': 'chief operating officer',
    'cmo': 'chief marketing officer',
    'cio': 'chief information officer',
    'cto': 'chief technology officer',
    'cdo': 'chief data officer',
    'cpo': 'chief product officer',
    'cxo': 'chief experience officer',
    'sde': 'software development engineer',
    'bdm': 'business development manager',
    'eng': 'engineer',
    'pmo': 'project management officer',
    'ict': 'information and communications technology',
    'sr': 'senior',
    'jr': 'junior',
    'mgr': 'manager',
    'dir': 'director',
    'prod': 'product',
    'mktg': 'marketing',
    'bizdev': 'business development',
    'cs': 'customer success',
    'cust': 'customer',
    'y': 'and',
    'ae': 'account executive',
    'm&a': 'mergers and acquisitions',
    'qa': 'quality assurance',
    'r&d': 'research and development',
    'it': 'information technology',
    'pm': 'project manager',
    'b2b': 'business to business',
    'b2c': 'business to consumer',
    'fp&a': 'financial planning and analysis'
}

# Tokens that should be removed entirely (mostly region/company/location noise).
# Fetch noise tokens from a file
NOISE_TOKENS = {
    'cz',
    'sk',
    'czsk',
    'emea',
    'india',
    'east',
    'bangladesh',
    'china',
    'italy',
    'spain',
    'france',
    'uk',
    'japan',
    'us',
    'u s ',
    'canada',
    'amazon',
    'australia',
    'germany',
    'asia',
    'europe',
    'latin america',
    'south america',
    'north america',
    'central america',
    'caribbean',
    'oceania',
    'africa',
    'czech republic',
    'czechia',
    'slovakia',
    'poland',
}

# Replacement rules for multi-token patterns that should collapse into one phrase.
# Note: '&' is replaced with 'and' before pattern matching, so 'r&d' becomes ('r', 'and', 'd').
SPECIAL_TOKEN_PATTERNS = {
    ('r', 'and', 'd'): 'research and development',
    ('m', 'and', 'a'): 'mergers and acquisitions',
    ('fp', 'and', 'a'): 'financial planning and analysis',
    ('e', 'commerce'): 'ecommerce',
}

def normalize_title(raw_title: str) -> str:
    """
    Normalize a single job title.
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
        if token in NOISE_TOKENS:
            continue
        # Check if token matches an abbreviation (including those with '&' like 'm&a').
        expanded = ABBREVIATIONS.get(token, token)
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


def is_probably_english(text: str) -> bool:
    """Use language detection to confirm whether a text is English."""
    cleaned = text.strip()
    if not cleaned:
        return True
    try:
        return detect(cleaned) == "en"
    except LangDetectException:
        return False


def pick_standardized_label(doc: str, topic_id: int, labels: Dict[int, str]) -> str:
    """
    Pick a standardized label for each title.
    - Prefer the generated BERTopic label.
    - Fall back to the cleaned document for outliers or empty labels.
    """
    label = labels.get(topic_id)
    if label:
        return label
    return doc


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for sampling and reproducibility."""
    parser = argparse.ArgumentParser(
        description="Normalize and cluster contact job titles."
    )
    parser.add_argument(
        "--sample-frac",
        type=float,
        default=0.1,
        help="Fraction of unique titles to cluster (0 < frac <= 1). "
        "Use 1.0 to process the full dataset once validated.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for sampling and modeling components.",
    )
    return parser.parse_args()


def main(sample_frac: float = 1.0, random_state: int = 42) -> None:
    """Run the end-to-end normalization + clustering pipeline."""
    # Load the contact data. low_memory=False avoids dtype warnings on mixed columns.
    df = pd.read_csv('data/in/sfdc_contact.csv', low_memory=False)

    # Get the job titles while dropping nulls and blank strings to avoid useless rows.
    job_title_series = df['job_title'].dropna()
    job_title_series = job_title_series[job_title_series.astype(str).str.strip() != '']

    # Normalize each title so we can later collapse duplicates via unique().
    normalized_titles = job_title_series.astype(str).apply(normalize_title)
    normalized_titles = normalized_titles[normalized_titles != '']

    # Get the unique job titles to reduce duplicate work downstream.
    unique_titles = normalized_titles.drop_duplicates().reset_index(drop=True)

    # Print the count of unique titles so we can verify the size quickly.
    print(f"Unique normalized titles: {len(unique_titles)}")

    # Optionally down-sample to speed up experimentation.
    if 0 < sample_frac < 1:
        sampled_titles = unique_titles.sample(
            frac=sample_frac,
            random_state=random_state,
        ).reset_index(drop=True)
        print(f"Sampling {len(sampled_titles)} titles (~{sample_frac:.0%}) for fast run.")
    else:
        sampled_titles = unique_titles

    # Prepare documents for embedding and clustering.
    documents = sampled_titles.tolist()

    # Load the multilingual embedding model once; reuse for all titles.
    embedding_model = SentenceTransformer("intfloat/multilingual-e5-large")
    embeddings = embedding_model.encode(
        documents,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    # Fit BERTopic on the embeddings so we get dense-aware clusters and topic labels.
    topic_model = BERTopic(
        language="multilingual",
        verbose=True,
        min_topic_size=50
    )
    topics, _ = topic_model.fit_transform(documents, embeddings=embeddings)

    # Build job-title-like labels by reusing the top representative document per topic.
    representative_docs = topic_model.get_representative_docs()
    topic_labels: Dict[int, str] = {}
    for topic_id, docs in representative_docs.items():
        if not docs:
            continue
        chosen_doc = next((doc for doc in docs if is_probably_english(doc)), docs[0])
        topic_labels[topic_id] = chosen_doc

    standardized_titles = [
        pick_standardized_label(doc, topic_id, topic_labels)
        for doc, topic_id in zip(documents, topics)
    ]

    # Report how many canonical labels we produced to gauge clustering coverage.
    unique_labels = sorted(set(standardized_titles))
    unique_standardized_count = len(unique_labels)
    print(f"Unique standardized titles: {unique_standardized_count}")

    # Build the final dataframe with standardized titles next to the cleaned originals.
    output_df = pd.DataFrame(
        {
            "job_title": documents,
            "standardized_job_title": standardized_titles,
        }
    )

    # Save the enriched job-title table for downstream taxonomy work.
    output_df.to_csv("data/out/contact_job_title.csv", index=False)

    # Also persist the unique standardized labels for downstream manual/LLM review.
    pd.DataFrame({"standardized_job_title": unique_labels}).to_csv(
        "data/out/standardized_job_titles_unique.csv",
        index=False,
    )


if __name__ == "__main__":
    DetectorFactory.seed = 42
    args = parse_args()
    main(sample_frac=args.sample_frac, random_state=args.random_state)
