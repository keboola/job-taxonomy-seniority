import pandas as pd
import numpy as np
import re
import os
from sentence_transformers import SentenceTransformer, util

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", None)


def load_keywords_seniority(path: str = "data/in/keywords_seniority.csv") -> dict:
    """
    Load keyword -> seniority mapping from a CSV file.
    This keeps the configuration outside of the code so we can easily tweak
    scores without changing the script.
    Expected columns: 'keyword', 'score'.
    """
    df_kw = pd.read_csv(path)
    # Ensure we have the right columns and convert scores to float.
    df_kw = df_kw[["keyword", "score"]].dropna()
    return dict(zip(df_kw["keyword"].astype(str), df_kw["score"].astype(float)))


# Preprocessing function
def preprocess_title(title: str) -> str:
    title = title.lower().strip()
    title = re.sub(r'[^a-záéíóúůýčďěňřšťž\s-]', '', title)  # remove punctuation except dash
    return title


# Keyword scoring
def get_keyword_score(
    title: str,
    keywords_seniority: dict
) -> tuple[float, str | None, str | None]:
    title_clean = preprocess_title(title)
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


def get_semantic_keyword_score(
        title_embedding,
        keyword_titles: list[str],
        keyword_embeddings,
        keywords_seniority: dict
    ) -> tuple[float, str, float]:
    """
    When no explicit keyword is present, we approximate the closest keyword by cosine similarity.
    We take the single most similar keyword to reduce noise from loosely related terms.
    """
    cos_scores = util.cos_sim(title_embedding, keyword_embeddings)[0]
    best_idx = int(cos_scores.argmax().item())
    best_keyword = keyword_titles[best_idx]
    best_similarity = float(cos_scores[best_idx].item())
    best_score = float(keywords_seniority[best_keyword])
    return best_score, best_keyword, best_similarity


# Cosine similarity / taxonomy scoring
def get_taxonomy_score(
    title_embedding,
    level3_titles,
    level3_embeddings,
    level3_seniority,
    top_k: int = 3,
) -> tuple[float, str | None]:
    """
    Compute a weighted seniority score from ISCO taxonomy and also return
    the single closest standardized occupation (minor_label).
    """
    cos_scores = util.cos_sim(title_embedding, level3_embeddings)[0]
    
    # Top-1 for standardized occupation label
    best_idx = int(cos_scores.argmax().item())
    best_label = level3_titles[best_idx] if 0 <= best_idx < len(level3_titles) else None

    # Top-k indices and scores for weighted seniority
    top_k_idx = cos_scores.topk(top_k).indices.tolist()
    top_k_scores = cos_scores[top_k_idx].tolist()

    # Weighted average of top-k taxonomy seniority
    vals, weights = [], []
    for idx, score in zip(top_k_idx, top_k_scores):
        seniority = level3_seniority.get(level3_titles[idx], np.nan)
        if not np.isnan(seniority):
            vals.append(seniority)
            weights.append(score)
    taxonomy_score = np.average(vals, weights=weights) if vals else np.nan
    return taxonomy_score, best_label


# Main processing
def process_roles(roles: pd.Series, model, level3_titles, level3_embeddings,
                  keywords_seniority, keyword_titles, keyword_embeddings,
                  level3_seniority) -> pd.DataFrame:
    data = []
    for title in roles:
        # Handle missing or empty titles explicitly: mark as unfilled (-1) and skip heavy inference.
        if pd.isna(title) or not str(title).strip():
            data.append({
                "title": title,
                "keyword_score": np.nan,
                "keyword_source": None,
                "keyword_label": None,
                "keyword_similarity": np.nan,
                "taxonomy_score": np.nan,
                "standardized_occupation": None,
                "predicted_seniority": -1.0
            })
            continue

        title_clean = preprocess_title(title)
        if not title_clean:
            data.append({
                "title": title,
                "keyword_score": np.nan,
                "keyword_source": None,
                "keyword_label": None,
                "keyword_similarity": np.nan,
                "taxonomy_score": np.nan,
                "standardized_occupation": None,
                "predicted_seniority": -1.0
            })
            continue
        title_embedding = model.encode(title_clean, convert_to_tensor=True)

        kw_score, kw_source, keyword_value = get_keyword_score(title, keywords_seniority)
        keyword_similarity = np.nan  # Direct matches do not rely on cosine similarity.

        if kw_source is None:
            # No literal keyword match, so we approximate the best keyword via embeddings.
            kw_score, closest_keyword, keyword_similarity = get_semantic_keyword_score(
                title_embedding,
                keyword_titles,
                keyword_embeddings,
                keywords_seniority
            )
            kw_source = "semantic"
            keyword_value = closest_keyword  # single keyword for semantic fallback

        taxonomy_score, standardized_occupation = get_taxonomy_score(
            title_embedding, 
            level3_titles, 
            level3_embeddings,
            level3_seniority
        )

        if kw_source == "semantic":
            # For semantic fallback, blend signals by averaging to avoid over-amplifying a single cue.
            pseudo_seniority = float(np.nanmean([kw_score, taxonomy_score]))
        else:
            combined_candidates = [
                score for score in (kw_score, taxonomy_score) if not np.isnan(score)
            ]
            # For direct keyword hits, keep the stronger signal.
            pseudo_seniority = max(combined_candidates) if combined_candidates else np.nan

        data.append({
            "title": title,
            "keyword_score": kw_score,
            "keyword_source": kw_source,
            "keyword_label": keyword_value,
            "keyword_similarity": keyword_similarity,
            "taxonomy_score": taxonomy_score,
            "standardized_occupation": standardized_occupation,
            "predicted_seniority": pseudo_seniority
        })
    return pd.DataFrame(data)


# Main function
def main():
    """
    This script now scores ISCO-08 minor groups instead of Revelio level-3 roles.
    
    Flow:
    1) Load unique ISCO-08 minor labels from data/in/isco_08.csv.
    2) Use the same keyword + taxonomy pipeline to estimate seniority for each minor_label.
    3) Save the enriched ISCO table with seniority scores for downstream use.
    """

    # Load the keyword seniority mapping once at import time.
    keywords_seniority = load_keywords_seniority()
    # Load ISCO-08 table (created earlier from isco.csv)
    # We expect at least the columns "minor_label" and "seniority" to be present.
    isco_path = "data/in/isco_08.csv"
    df_isco = pd.read_csv(isco_path)

    # Use only the text of the minor group as input to the seniority model.
    # Example values: "Retail Sales", "Product Manager", "Cashier", etc.
    roles = df_isco["minor_label"].fillna("")

    # Initialize model and embeddings once.
    # We switch to a stronger multilingual model (MPNet-based) to get better semantic similarity
    # across many languages. This should improve how well we capture nuances in job titles.
    model = SentenceTransformer("sentence-transformers/LaBSE")

    # We treat each minor_label as a reference title with a pre-assigned seniority score.
    level3_titles_list = list(df_isco["minor_label"].dropna().unique())
    level3_embeddings_tensor = model.encode(level3_titles_list, convert_to_tensor=True)
    # Map from minor_label -> numeric seniority (0–7) from the ISCO table.
    level3_seniority_map = dict(zip(df_isco["minor_label"], df_isco["seniority"]))
    keyword_titles_list = list(keywords_seniority.keys())
    keyword_embeddings_tensor = model.encode(keyword_titles_list, convert_to_tensor=True)

    # Compute seniority features for each ISCO minor label.
    df_seniority = process_roles(
        roles,
        model,
        level3_titles_list,
        level3_embeddings_tensor,
        keywords_seniority,
        keyword_titles_list,
        keyword_embeddings_tensor,
        level3_seniority_map
    )

    # Attach the scores back, but only keep the ISCO minor label itself.
    # We intentionally drop the description so the output stays minimal and focused.
    df_isco_enriched = df_isco[["minor_label"]].copy()
    df_isco_enriched["keyword_score"] = df_seniority["keyword_score"]
    df_isco_enriched["keyword_source"] = df_seniority["keyword_source"]
    df_isco_enriched["keyword_label"] = df_seniority["keyword_label"]
    df_isco_enriched["keyword_similarity"] = df_seniority["keyword_similarity"]
    df_isco_enriched["taxonomy_score"] = df_seniority["taxonomy_score"]
    # For ISCO minor labels, the standardized occupation is effectively the closest
    # minor_label for that text. We keep it for consistency with employees.
    df_isco_enriched["standardized_occupation"] = df_seniority["standardized_occupation"]
    df_isco_enriched["predicted_seniority"] = df_seniority["predicted_seniority"]

    # Sort ISCO minor groups by predicted seniority, highest first, for quick inspection.
    df_isco_sorted = df_isco_enriched.sort_values(by="predicted_seniority", ascending=False)
    preview_columns = [
        "minor_label",
        "standardized_occupation",
        "keyword_score",
        "keyword_source",
        "keyword_label",
        "taxonomy_score",
        "predicted_seniority"
    ]
    print("\nTop-20 ISCO-08 minor groups by predicted_seniority:")
    print(df_isco_sorted[preview_columns].head(20))

    # Ensure output directory exists.
    os.makedirs("data/out", exist_ok=True)

    # Save the full enriched ISCO table for downstream processing.
    output_isco_path = "data/out/isco_08_seniority.csv"
    df_isco_sorted.to_csv(output_isco_path, index=False)
    print(f"\nSaved ISCO-08 minor_label seniority table to: {output_isco_path}")

    # Predict seniority for employees from employee.csv using the same
    # ISCO + keyword + LaBSE pipeline.
    employee_path = "data/in/employee.csv"
    df_employee = pd.read_csv(employee_path)

    # We use the job_title column as the free-text title.
    employee_titles = df_employee["job_title"].fillna("")

    # Reuse the same model, taxonomy (ISCO minor labels) and keyword embeddings.
    employee_scores = process_roles(
        employee_titles,
        model,
        level3_titles_list,
        level3_embeddings_tensor,
        keywords_seniority,
        keyword_titles_list,
        keyword_embeddings_tensor,
        level3_seniority_map
    )

    # Merge scores back onto the employee records.
    employee_enriched = df_employee.copy()
    employee_enriched["keyword_score"] = employee_scores["keyword_score"]
    employee_enriched["keyword_source"] = employee_scores["keyword_source"]
    employee_enriched["keyword_label"] = employee_scores["keyword_label"]
    employee_enriched["keyword_similarity"] = employee_scores["keyword_similarity"]
    employee_enriched["taxonomy_score"] = employee_scores["taxonomy_score"]
    # Standardized occupation = closest ISCO minor_label by embeddings.
    employee_enriched["standardized_occupation"] = employee_scores["standardized_occupation"]
    employee_enriched["predicted_seniority"] = employee_scores["predicted_seniority"]

    # Sort for a quick preview of the most senior employees.
    employee_sorted = employee_enriched.sort_values(
        by="predicted_seniority", ascending=False
    )

    employee_preview_cols = [
        "full_name",
        "job_title",
        "keyword_score",
        "keyword_source",
        "keyword_label",
        "taxonomy_score",
        "standardized_occupation",
        "predicted_seniority",
    ]

    print("\nTop-10 employees by predicted_seniority (ISCO-based):")
    print(employee_sorted[employee_preview_cols].head(10))

    # Save employee predictions for downstream use.
    output_employee_path = "data/out/employee_predicted_isco.csv"
    # Keep original employee columns first, then model outputs, with
    # standardized_occupation directly before predicted_seniority.
    base_cols = list(df_employee.columns)
    extra_cols = [
        "keyword_score",
        "keyword_source",
        "keyword_label",
        "keyword_similarity",
        "taxonomy_score",
        "standardized_occupation",
        "predicted_seniority",
    ]
    employee_sorted[base_cols + extra_cols].to_csv(output_employee_path, index=False)
    print(f"\nSaved employee ISCO-based seniority table to: {output_employee_path}")

    # Also save a simple lookup table: job_title -> standardized_occupation.
    # This helps us inspect and refine the ISCO mapping separately from seniority.
    title_isco = (
        employee_sorted[["job_title", "standardized_occupation"]]
        .drop_duplicates()
        .sort_values(by=["job_title", "standardized_occupation"])
    )
    output_title_isco_path = "data/out/job_title_to_isco.csv"
    title_isco.to_csv(output_title_isco_path, index=False)
    print(f"Saved job_title to standardized_occupation table to: {output_title_isco_path}")


if __name__ == "__main__":
    main()
