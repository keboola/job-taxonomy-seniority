import pandas as pd
import numpy as np
import re
import os
from sentence_transformers import SentenceTransformer, util
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", None)

keywords_seniority = {
    # Intern / Entry-level
    "intern": 0,
    "stažista": 0,
    "trainee": 0,
    "praktikant": 0,
    "entry": 0,
    "junior": 1,
    "mladší": 1,
    "assistant": 1,
    "asistent": 1,
    "associate": 1,
    
    # Early-mid level
    "junior specialist": 2, 
    "mladší specialista": 2, 
    "associate engineer": 2, 
    "junior engineer": 2, 
    "junior analyst": 2, 
    "juniorní analytik": 2,
    
    # Mid-level / Medior
    "medior": 3, 
    "mid-level": 3, 
    "specialist": 3, 
    "specialista": 3, 
    "coordinator": 3, 
    "koordinátor": 3, 
    "engineer": 3, 
    "technik": 3, 
    "analyst": 3,
    "analytik": 3,
    "account executive": 3,
    
    # Mid-senior / pre-senior
    "senior specialist": 4, 
    "senior engineer": 4, 
    "senior analyst": 4, 
    "vedoucí specialista": 4,
    
    # Senior / Experienced
    "senior": 5, 
    "starší": 5, 
    "experienced": 5, 
    "team lead": 5,
    "vedoucí týmu": 5,
    "lead": 6, 
    "vedoucí": 6, 
    "head": 6, 
    "vedoucí pracovník": 6, 
    "principal": 5, 
    "expert": 5, 
    "odborník": 5,
    
    # Management / Executive
    "manager": 5, 
    "ředitel": 7, 
    "director": 7, 
    "vp": 7,
    "chief": 7,
    "c-level": 7,
    "executive": 7,
    "výkonný": 7,
    "head of": 6,
    "head of department": 6,
    "senior manager": 6,
    "general manager": 7,
    "co-founder": 7,
    "cofounder": 7,
    "founder": 7,
    "ceo": 7,
    "cto": 6,
    "cmo": 6,
    "cro": 6,
    "cfo": 6,
    "cdo": 6,
    "cio": 6

}

# Level 3 taxonomy with estimated seniority (0 = lowest, 7 = highest)
level3_seniority = {
    # Receptionist
    "Flight Attendant": 3,
    "Receptionist": 1,
    "Front Office Manager": 5,
    "Travel Specialist": 2,
    "Security Specialist": 2,
    "Service Manager": 4,
    "Pilot": 5,

    # Retail Sales
    "Parts Specialist": 2,
    "Sales Service Representative": 2,
    "Loss Prevention": 2,
    "Branch Manager": 6,
    "Zone Manager": 5,
    "Branch Operations Manager": 5,
    "Retail Sales": 2,
    "Store Manager": 5,
    "Genius": 3,

    # Customer Service
    "Customer Relations": 3,
    "Customer Experience Specialist": 3,
    "Customer Service Officer": 2,
    "Customer Services": 2,
    "Resolution Specialist": 3,
    "Customer Solutions Specialist": 3,
    "Customer Support": 2,
    "Tech Support": 2,
    "Order Management Specialist": 3,
    "Customer Service Coordinator": 3,
    "Sales Administrator": 3,
    "Customer Opperations Specialist": 3,
    "Sales Support": 2,
    "Vendor Management": 4,
    "CSR": 2,
    "Call Center Operator": 1,
    "Service Representative": 2,
    "Retention Specialist": 3,
    "Customer Service Agent": 2,
    "Customer Service": 2,
    "Subject Matter Expert": 5,
    "CS": 5,

    # Merchandiser
    "Beauty Advisor": 2,
    "Stylist": 2,
    "Visual Merchandiser": 3,
    "Merchandiser": 3,

    # Sales Associate
    "Sales and Marketing Specialist": 4,
    "Business Development": 4,
    "Search Specialist": 3,
    "Account Manager": 5,
    "Sales Engineer": 4,
    "Sales Associate": 3,
    "Sales Operations": 3,
    "Customer Development": 3,
    "Key Account Manager": 5,
    "Commercial Manager": 6,
    "Commercial Operations": 5,
    "Central Region Manager": 6,
    "Trade Specialist": 4,
    "Inside Sales": 3,
    "Service Sales": 3,
    "Account Representative": 3,
    "Customer Success Specialist": 4,
    "Business Account Manager": 5,
    "CRM": 3,
    "Senior Sales Development Representative": 5,

    # Sales Representative
    "Promoter": 1,
    "Sales Representative": 3,
    "Brand Ambassador": 2,
    "Sales Officer": 3,
    "Sales Consultant": 3,
    "Small Business Specialist": 3,
    "Medical Sales Representative": 4,
    "Sales Training Specialist": 4,
    "Pharmaceutical Sales Representative": 4,

    # Product Manager
    "Product Marketing": 4,
    "Product Manager": 5,
    "Market Access Manager": 5,
    "Alliance Manager": 5,
    "Market Research": 3,
    "Engagement Manager": 6,
    "Corporate Strategy": 6,
    "Strategy Consultant": 5,
    "Innovation Specialist": 5,

    # Crew Member
    "Crew Member": 1,
    "Game Associate": 1,
    "Sandwich Artist": 0,
    "Cook": 1,
    "Baker": 1,
    "Server": 1,
    "Bartender": 1,
    "Floor Associate": 1,
    "Chef": 5,
    "Restaurant Manager": 5,
    "Location Manager": 5,
    "Housekeeper": 1,

    # Solution Specialist
    "Solution Consultant": 5,
    "Technical Account Manager": 5,
    "Presales Consultant": 5,
    "Solutions Specialist": 5,

    # Cashier
    "Unemployed": 0,
    "Home Department Manager": 4,
    "Cleaner": 0,
    "Conseiller commercial": 2,
    "Cajero": 1,
    "Pharmacy Technician": 2,
    "Pharmacist": 4,
    "Cashier": 1,
    "Sales Floor Associate": 1,
    "Stocker": 0,
    "Shop Employee": 0,
    "Produce Associate": 1,
    "Optician": 2,
    "Postman": 1
}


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
def get_taxonomy_score(title_embedding, level3_titles, level3_embeddings,
                       level3_seniority, top_k=3) -> float:
    """
    This function converts the embedding similarity into a weighted seniority score.
    We only rely on level 3 taxonomy because it carries the most granular signal.
    """
    cos_scores = util.cos_sim(title_embedding, level3_embeddings)[0]
    
    # Top-k indices and scores
    top_k_idx = cos_scores.topk(top_k).indices.tolist()
    top_k_scores = cos_scores[top_k_idx].tolist()
    
    # Weighted average of top-k taxonomy seniority
    vals, weights = [], []
    for idx, score in zip(top_k_idx, top_k_scores):
        seniority = level3_seniority.get(level3_titles[idx], np.nan)
        if not np.isnan(seniority):
            vals.append(seniority)
            weights.append(score)
    return np.average(vals, weights=weights) if vals else np.nan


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

        taxonomy_score = get_taxonomy_score(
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
            "predicted_seniority": pseudo_seniority
        })
    return pd.DataFrame(data)


# Main function
def main():
    # Load CSV
    file_path = "data/in/job_descriptions.csv"
    df_roles = pd.read_csv(file_path)
    # Limit processing to the first 100 rows to speed up current inference runs.
    # This keeps the script responsive while we validate the pipeline on a smaller slice.
    df_roles = df_roles.head(100)
    roles = df_roles["Role"]

    # Initialize model and embeddings
    model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
    level3_titles_list = list(level3_seniority.keys())
    level3_embeddings_tensor = model.encode(level3_titles_list, convert_to_tensor=True)
    keyword_titles_list = list(keywords_seniority.keys())
    keyword_embeddings_tensor = model.encode(keyword_titles_list, convert_to_tensor=True)

    # Process roles
    df_seniority = process_roles(
        roles,
        model,
        level3_titles_list,
        level3_embeddings_tensor,
        keywords_seniority,
        keyword_titles_list,
        keyword_embeddings_tensor,
        level3_seniority
    )

    # Sort roles by predicted seniority in descending order to highlight the most senior titles first.
    # We display the top 10 to keep the console output concise and focused on the highest scores.
    df_seniority_sorted = df_seniority.sort_values(by="predicted_seniority", ascending=False)
    # Keep the console preview focused on the blended signals while the full DataFrame preserves diagnostics.
    preview_columns = ["title", "keyword_score", "keyword_source", "keyword_label", "taxonomy_score", "predicted_seniority"]
    print("\nTop-10 roles by predicted_seniority:")
    print(df_seniority_sorted[preview_columns].head(10))

    # Ensure output directory exists so downstream tooling can pick up the artifacts.
    os.makedirs("data/out", exist_ok=True)

    # Process employees from the HR snapshot so we can inspect current internal roles.
    employee_path = "data/in/employee.csv"
    df_employee = pd.read_csv(employee_path)
    employee_titles = df_employee["job_title"].fillna("")

    employee_scores = process_roles(
        employee_titles, 
        model, 
        level3_titles_list, 
        level3_embeddings_tensor,
        keywords_seniority, 
        keyword_titles_list, 
        keyword_embeddings_tensor,
        level3_seniority
    )

    # Merge computed scores back onto the employee records so we preserve identifiers.
    employee_enriched = df_employee.copy()
    employee_enriched["keyword_score"] = employee_scores["keyword_score"]
    employee_enriched["keyword_source"] = employee_scores["keyword_source"]
    employee_enriched["keyword_label"] = employee_scores["keyword_label"]
    employee_enriched["taxonomy_score"] = employee_scores["taxonomy_score"]
    employee_enriched["predicted_seniority"] = employee_scores["predicted_seniority"]

    employee_sorted = employee_enriched.sort_values(by="predicted_seniority", ascending=False)
    employee_preview_columns = [
        "full_name",
        "job_title",
        "keyword_score",
        "keyword_source",
        "keyword_label",
        "taxonomy_score",
        "predicted_seniority"
    ]

    print("\nTop-10 employees by predicted_seniority:")
    print(employee_sorted[employee_preview_columns].head(10))

    # Export both datasets so downstream tooling can pick them up directly.
    employee_sorted.to_csv("data/out/employee_predicted_new.csv", index=False)
    df_seniority_sorted.to_csv("data/out/job_descriptions_predicted_new.csv", index=False)


if __name__ == "__main__":
    main()
