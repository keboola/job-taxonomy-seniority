import pandas as pd
import numpy as np
import re
import os
from sentence_transformers import SentenceTransformer, util
from sklearn.ensemble import RandomForestRegressor


# 1️. Define keywords with estimated seniority (0-7)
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
    "ceo": 7
}

# Secondary keywords act as a gentle fallback when primary matches fail.
# These are broader role descriptors that still give us a signal about seniority.
# We intentionally keep their scores conservative so they do not overpower taxonomy estimates.
secondary_keywords_seniority = {
    "designer": 3,
    "consultant": 4,
    "developer": 3,
    "programmer": 3,
    "engineer": 3,
    "analyst": 3,
    "specialist": 3,
    "advisor": 3,
    "coordinator": 2,
    "assistant": 1
}



# 2️. Revelio Labs pseudo-seniority estimates
level1_seniority = {
    "Receptionist": 1, 
    "Retail Sales": 2, 
    "Customer Service": 2,
    "Merchandiser": 2, 
    "Sales Associate": 3, 
    "Sales Representative": 3,
    "Product Manager": 5, 
    "Crew Member": 1, 
    "Solution Specialist": 4,
    "Cashier": 1
}

# Level 2 taxonomy with estimated seniority (0 = lowest, 7 = highest)
level2_seniority = {
    # Receptionist
    "Receptionist": 1,
    "Security Specialist": 2,
    "Pilot": 5,

    # Retail Sales
    "Sales Service Representative": 2,
    "Loss Prevention": 2,
    "Branch Manager": 6,
    "Retail Sales": 2,
    "Genius": 3,

    # Customer Service
    "Customer Experience Specialist": 3,
    "Customer Support": 3,
    "Sales Support": 3,
    "Vendor Management": 4,
    "Customer Service": 2,
    "Subject Matter Expert": 5,

    # Merchandiser
    "Stylist": 2,
    "Merchandizer": 3,

    # Sales Associate
    "Account Manager": 5,
    "Sales Engineer": 4,
    "Sales Associate": 3,
    "Commercial Manager": 6,
    "Inside Sales": 3,
    "Customer Success Specialist": 4,

    # Sales Representative
    "Sales Representative": 3,
    "Sales Training Specialist": 4,

    # Product Manager
    "Product Manager": 5,
    "Market Research": 3,
    "Corporate Strategy": 6,

    # Crew Member
    "Crew Member": 1,
    "Restaurant Manager": 5,

    # Solution Specialist
    "Solution Specialist": 5,

    # Cashier
    "Cleaner": 0,
    "Conseiller commercial": 2,
    "Pharmacy Technician": 2,
    "Cashier": 1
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
    keywords_seniority: dict,
    secondary_keywords: dict | None = None
) -> tuple[float, str | None]:
    title_clean = preprocess_title(title)
    primary_scores = [
        score for kw, score in keywords_seniority.items()
        if re.search(rf'\b{re.escape(kw)}\b', title_clean)
    ]

    if primary_scores:
        # Primary keywords are our strongest signal, so we surface them directly.
        return max(primary_scores), "primary"

    # Secondary keywords give us a softer match when no primary keyword is present.
    if secondary_keywords:
        secondary_scores = [
            score for kw, score in secondary_keywords.items()
            if re.search(rf'\b{re.escape(kw)}\b', title_clean)
        ]
        if secondary_scores:
            # Secondary keywords are weaker indicators, so we blend them with taxonomy later.
            return max(secondary_scores), "secondary"

    # No keyword signal detected.
    return np.nan, None


# Cosine similarity / taxonomy scoring
def get_taxonomy_scores(title: str, model, level3_titles, level3_embeddings,
                        level1_seniority, level2_seniority, level3_seniority, top_k=3) -> dict:
    
    title_emb = model.encode(preprocess_title(title), convert_to_tensor=True)
    cos_scores = util.cos_sim(title_emb, level3_embeddings)[0]
    
    # Top-k indices and scores
    top_k_idx = cos_scores.topk(top_k).indices.tolist()
    top_k_scores = cos_scores[top_k_idx].tolist()
    
    # Weighted average of top-k taxonomy seniority
    def weighted_avg(level_dict):
        vals, weights = [], []
        for idx, score in zip(top_k_idx, top_k_scores):
            seniority = level_dict.get(level3_titles[idx], np.nan)
            if not np.isnan(seniority):
                vals.append(seniority)
                weights.append(score)
        return np.average(vals, weights=weights) if vals else np.nan
    
    return {
        "level1": weighted_avg(level1_seniority),
        "level2": weighted_avg(level2_seniority),
        "level3": weighted_avg(level3_seniority)
    }


# Main processing
def process_roles(roles: pd.Series, model, level3_titles, level3_embeddings,
                  keywords_seniority, secondary_keywords_seniority,
                  level1_seniority, level2_seniority, level3_seniority) -> pd.DataFrame:
    data = []
    for title in roles:
        kw_score, kw_source = get_keyword_score(title, keywords_seniority, secondary_keywords_seniority)
        tax_scores = get_taxonomy_scores(title, model, level3_titles, level3_embeddings,
                                         level1_seniority, level2_seniority, level3_seniority)
        # We prioritise explicit signals in this order:
        # 1. Primary keywords take full precedence because they directly encode seniority (e.g., "senior").
        # 2. Secondary keywords are averaged with the level 3 taxonomy score to keep their softer signal grounded.
        # 3. When no keyword exists, we fall back to the detailed taxonomy estimate alone.
        if kw_source == "primary":
            pseudo_seniority = kw_score
        elif kw_source == "secondary":
            pseudo_seniority = np.nanmean([kw_score, tax_scores["level3"]])
        else:
            pseudo_seniority = tax_scores["level3"]
        data.append({
            "title": title,
            "keyword_score": kw_score,
            "keyword_source": kw_source,
            "level1_score": tax_scores["level1"],
            "level2_score": tax_scores["level2"],
            "level3_score": tax_scores["level3"],
            "predicted_seniority": pseudo_seniority
        })
    return pd.DataFrame(data)


# Optional: semi-supervised regressor
def train_regressor(df: pd.DataFrame) -> RandomForestRegressor:
    X = df[["keyword_score", "level1_score", "level2_score", "level3_score"]].fillna(0)
    y = df["predicted_seniority"]
    regressor = RandomForestRegressor(n_estimators=100, random_state=42)
    regressor.fit(X, y)
    return regressor


# Main function
# Initialize model and embeddings (shared for all predictions)
model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
level3_titles_list = list(level3_seniority.keys())
level3_embeddings_tensor = model.encode(level3_titles_list, convert_to_tensor=True)

# Load employee table from Keboola input mapping
employee_path = "in/tables/employee.csv"
df_employee = pd.read_csv(employee_path)
employee_titles = df_employee["job_title"].fillna("")

employee_scores = process_roles(employee_titles, model, level3_titles_list, level3_embeddings_tensor,
                                keywords_seniority, secondary_keywords_seniority,
                                level1_seniority, level2_seniority, level3_seniority)

# Merge computed scores back onto the employee records so we preserve identifiers.
employee_enriched = df_employee.copy()
employee_enriched["keyword_score"] = employee_scores["keyword_score"]
employee_enriched["keyword_source"] = employee_scores["keyword_source"]
employee_enriched["level1_score"] = employee_scores["level1_score"]
employee_enriched["level2_score"] = employee_scores["level2_score"]
employee_enriched["level3_score"] = employee_scores["level3_score"]
employee_enriched["predicted_seniority"] = employee_scores["predicted_seniority"]

employee_sorted = employee_enriched.sort_values(by="predicted_seniority", ascending=False)
employee_preview_columns = ["full_name", "job_title", "keyword_score", "keyword_source",
                            "level3_score", "predicted_seniority"]

print("\nTop-10 employees by predicted_seniority (Keboola run):")
print(employee_sorted[employee_preview_columns].head(10))

# Ensure Keboola output directory exists and save the result
employee_sorted.to_csv("out/tables/employee_seniority_predicted.csv", index=False)
