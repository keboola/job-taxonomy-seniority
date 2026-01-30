This project contains a small, self-contained pipeline that estimates **job seniority** using a **hybrid model**:

- **Embeddings model**: multilingual sentence transformer `sentence-transformers/LaBSE`.
- **Keyword rules**: configurable in `data/in/keywords_seniority.csv`.
- **Standardized taxonomy**: ISCO-08 `minor_label` groups with manual seniority scores in `data/in/isco_08.csv`.

The goal is to get a **stable, interpretable seniority signal** that:

- Highlights **important stakeholders** (C-level, VP, Directors, Heads, key managers, senior professionals).
- Still works for **free-text titles** (employees, external roles) in multiple languages.

---

### Input data

- **`data/in/isco.csv`**  
  Raw ISCO-08 data (official classification).

- **`data/in/isco_08.csv`**  
  - One row per ISCO **minor group**.  
  - Columns:
    - `minor_label`: standardized ISCO-08 minor group name.
    - `seniority`: our manual 0–7 score (0 = lowest, 7 = highest), tuned for a tech company and stakeholder focus.

- **`data/in/keywords_seniority.csv`**  
  - Free-form keyword mapping used for quick seniority hints.  
  - Columns:
    - `keyword`: text to search in job titles (e.g. `junior`, `senior`, `manager`, `vp`, `ceo`, `product owner`).
    - `score`: numeric 0–7 seniority weight.

- **`data/in/employee.csv`**  
  - Internal employee snapshot.  
  - Must contain:
    - `full_name`
    - `job_title`
    - plus any other HR fields you need downstream.

---

### Core logic in `seniority_level_isco.py`

#### 1. Loading configuration

- The script first loads:
  - `keywords_seniority` from `data/in/keywords_seniority.csv` into a Python `dict[keyword -> float]`.
  - ISCO taxonomy from `data/in/isco_08.csv` into:
    - `level3_titles_list`: list of `minor_label` strings.
    - `level3_seniority_map`: `dict[minor_label -> seniority (0–7)]`.

- It then initializes the **LaBSE** model once:
  - Encodes all ISCO `minor_label` values into `level3_embeddings_tensor`.
  - Encodes all keyword strings into `keyword_embeddings_tensor`.

This keeps all heavy work (embeddings) outside the main per-row loop.

#### 2. Preprocessing titles

- Function `preprocess_title(title: str) -> str`:
  - Lowercases the text.
  - Strips whitespace.
  - Removes most punctuation except dashes (good for `c-level`, `mid-level`, etc.).

This makes keyword detection and embedding more stable.

#### 3. Keyword scoring (symbolic component)

There are two stages:

- **Direct match** – `get_keyword_score(...)`:
  - Searches the preprocessed title for **exact keyword tokens** from `keywords_seniority`.
  - If it finds any:
    - It returns:
      - `keyword_score`: **average** of all matched keyword scores (so a title like “Senior Principal Engineer” blends both).
      - `keyword_source = "primary"`.
      - `keyword_label`: list of matched keywords.

- **Semantic fallback** – `get_semantic_keyword_score(...)`:
  - Used when no direct keyword match is found.
  - Steps:
    - Compute cosine similarity between the **title embedding** and all **keyword embeddings**.
    - Take only the **single best keyword**.
    - Return:
      - `best_score`: seniority score of that keyword.
      - `best_keyword`: name of that keyword.
      - `best_similarity`: similarity value (for diagnostics).

This gives us a symbolic seniority hint even when the exact keyword is not present but the title is semantically close (e.g. a non-English title).

#### 4. ISCO taxonomy scoring (embedding + manual seniority)

- Function `get_taxonomy_score(...)`:
  - Computes cosine similarity between the **title embedding** and all ISCO `minor_label` embeddings.
  - Picks top-`k` closest ISCO groups (default `k=3`).
  - For each of these top-`k`:
    - Looks up their **manual ISCO seniority** from `level3_seniority_map`.
    - Computes a **weighted average** where:
      - Weights = cosine similarity.
      - Values = ISCO `seniority` (0–7).

Result: a **taxonomy_score** that is:

- High if the title is close to high-seniority ISCO groups (e.g. managers, senior professionals).
- Low if it is close to low-seniority groups (e.g. labourers, elementary occupations).

#### 5. Hybrid combination (keyword + ISCO)

The main worker `process_roles(...)` does this per title:

1. **Handle empty titles**:
   - If `job_title` is missing/empty, it returns:
     - `predicted_seniority = -1.0` (explicit "no signal").

2. **Compute embeddings and scores**:
   - Embed the cleaned title with LaBSE.
   - Compute:
     - `keyword_score`, `keyword_source`, `keyword_label`, `keyword_similarity`.
     - `taxonomy_score` using the ISCO minor groups.

3. **Blend logic**:

- If `keyword_source == "semantic"` (no direct keyword, we used embedding fallback):

  - We **average** the two signals:

    - `pseudo_seniority = mean(keyword_score, taxonomy_score)` (ignoring NaNs).

  - Rationale: both signals are somewhat noisy in this case, so averaging prevents over-trust in a single weak cue.

- Else (we have a direct keyword hit, `keyword_source == "primary"`):

  - We take the **maximum**:

    - `pseudo_seniority = max(keyword_score, taxonomy_score)` (ignoring NaNs).

  - Rationale: direct keywords like `ceo`, `vp`, `director`, `senior` are strong priors.
    - If taxonomy suggests a lower seniority, we **trust the clear keyword**.

The final **`predicted_seniority`** column in the output is equal to this `pseudo_seniority`.

---

### What `seniority_level_isco.py` produces

When you run:

```bash
python src/utils/seniority_level_isco.py
```

the script generates two main outputs:

- **`data/out/isco_08_seniority.csv`**
  - One row per ISCO minor label.
  - Columns:
    - `minor_label`
    - `keyword_score`, `keyword_source`, `keyword_label`, `keyword_similarity`
    - `taxonomy_score`
    - `predicted_seniority`
  - This is a **calibrated ISCO-based seniority table**, combining your manual `seniority` and model signals.

- **`data/out/employee_predicted_isco.csv`**
  - One row per employee from `data/in/employee.csv`.
  - Original columns (e.g. `employee_id`, `full_name`, `job_title`, `team`, `location`, …).
  - Plus:
    - `keyword_score`
    - `keyword_source` (`primary` / `semantic` / `None`)
    - `keyword_label` (matched keywords or closest keyword)
    - `keyword_similarity` (only for semantic fallback)
    - `taxonomy_score` (ISCO-based embedding + manual seniority)
    - `predicted_seniority` (final blended seniority)

This gives you **transparent diagnostics**:

- You can see **why** a given seniority was chosen (which keyword and which ISCO group drove it).
- You can refine:
  - `data/in/isco_08.csv` if some standardized occupations are too low/high.
  - `data/in/keywords_seniority.csv` if some keywords are mis-weighted.

---

### Interpreting the scores (0–7)

A simple, practical interpretation for your use case:

- **6–7**: Executive / key stakeholders (C-level, VP, Directors, Heads, very senior managers).
- **4–5.5**: Senior ICs and important managers (Senior Engineer, Principal Engineer, Senior Controller, Product Owner, Technical Account Manager, etc.).
- **2.5–4**: Mid-level professionals and specialists (Engineers, Designers, Consultants, Customer Success, etc.).
- **0–2.5**: Entry-level, internships, support roles, or low-information titles.

These bands are not hard constraints, but they are useful for:

- Prioritizing **who to talk to first** in accounts.
- Segmenting employees into seniority tiers for reporting or routing.

Because both ISCO and keywords are **externalized to CSV files**, you can refine this behavior over time **without touching the Python code**. Use:

- `data/in/isco_08.csv` to tune standardized occupation seniority.
- `data/in/keywords_seniority.csv` to tune direct and semantic keyword influence.
