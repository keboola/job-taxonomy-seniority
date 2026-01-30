# Algorithm Tables Documentation

This document explains the input tables used in the seniority level prediction algorithm.

## Overview

The algorithm predicts job seniority levels and standardizes job titles by matching input job titles against a taxonomy and keyword database. It uses several configuration tables to normalize, match, and classify job titles.

---

## Input Tables

### 1. **sfdc / contact** → `in/tables/contact.csv`

**Purpose:** Main input table containing contact/employee records with job titles to be processed.

**Required Columns:**
- `contact_id` - Unique identifier for each contact/employee
- `job_title` - The raw job title that needs to be standardized and scored

**How it's used:**
- The algorithm processes each `job_title` from this table
- Outputs predictions back to this table with additional columns: `standardized_job_title`, `department`, and `predicted_seniority`

**Example:**
```
contact_id,job_title
123,VP Product
456,Senior Data Analyst
789,Product R&D Manager
```

---

### 2. **job_taxonomy_seniority / abbreviations** → `in/tables/abbreviations.csv`

**Purpose:** Maps common abbreviations to their full expanded forms for text normalization.

**Columns:**
- `abbreviation` - The abbreviated form (e.g., "vp", "r&d", "cto")
- `expansion` - The full expanded form (e.g., "vice president", "research and development", "chief technology officer")

**How it's used:**
- During text preprocessing, abbreviations in job titles are expanded to their full forms
- This improves matching accuracy by normalizing variations (e.g., "VP Marketing" → "vice president marketing")
- Used in the `normalize_title()` function

**Example:**
```
abbreviation,expansion
vp,vice president
r&d,research and development
cto,chief technology officer
cfo,chief financial officer
```

---

### 3. **job_taxonomy_seniority / keywords_seniority** → `in/tables/keywords_seniority.csv`

**Purpose:** Maps seniority-related keywords to their corresponding seniority scores (0-7 scale).

**Columns:**
- `keyword` - A keyword or phrase that indicates seniority level
- `seniority` - Numeric score from 0 (lowest/entry-level) to 7 (highest/executive)

**How it's used:**
- Direct keyword matching: if a job title contains a keyword, it gets the corresponding seniority score
- Used as one of two signals for seniority prediction (the other being taxonomy matching)
- If keyword match exists: final score = max(keyword_score, taxonomy_score)
- If no keyword match: final score = taxonomy_score only

**Seniority Scale:**
- **0**: Intern/Entry-level (intern, trainee, entry)
- **1**: Junior/Assistant (junior, assistant, associate)
- **2**: Early-mid level (junior specialist, junior engineer)
- **3**: Mid-level (specialist, engineer, analyst, coordinator)
- **4**: Mid-senior (senior specialist, senior engineer, senior analyst)
- **5**: Senior (senior, experienced, team lead, manager, principal, expert)
- **6**: Lead/Head (lead, vedoucí, head, senior manager, C-level executives like CTO, CFO)
- **7**: Executive/Director (director, VP, chief, CEO, founder, general manager)

**Example:**
```
keyword,seniority
intern,0
junior,1
engineer,3
senior,5
manager,5
director,7
ceo,7
```

---

### 4. **job_taxonomy_seniority / standardized_job_titles** → `in/tables/standardized_job_titles.csv`

**Purpose:** Taxonomy of standardized job titles with their seniority levels and departments.

**Columns:**
- `standardized_job_title` - A canonical job title from the taxonomy
- `seniority` - Numeric seniority score (0-7) for this standardized title
- `department` - Department/functional area (e.g., "Sales", "Data & Analytics", "Marketing")

**How it's used:**
- Semantic matching: uses embedding model to find the closest matching standardized title
- The algorithm encodes both the input job title and all taxonomy titles using a multilingual embedding model
- Finds the best match using cosine similarity
- Returns the matched title's seniority score and department
- If similarity is below threshold (0.3), returns NaN to avoid poor matches

**Example:**
```
standardized_job_title,seniority,department
data scientist,3,Data & Analytics
senior data analyst,4,Data & Analytics
director of analytics,7,Data & Analytics
product manager,5,Product R&D
research and development manager,5,Product R&D
```

---

### 5. **job_taxonomy_seniority / noise_tokens** → `in/tables/noise_tokens.csv`

**Purpose:** List of tokens (words) that should be removed during text normalization as they add noise.

**Columns:**
- `token` - A word or phrase to be removed from job titles

**How it's used:**
- During text preprocessing, these tokens are filtered out before matching
- Typically includes location names, region names, company names, and other non-relevant terms
- Helps focus matching on the actual job function rather than geographic/company context

**Example:**
```
token
cz
sk
emea
india
amazon
prague
```

---

## Algorithm Flow

1. **Load all tables** - Read all CSV files into memory
2. **For each job title in contact.csv:**
   - **Normalize text:**
     - Expand abbreviations using `abbreviations.csv`
     - Remove noise tokens using `noise_tokens.csv`
     - Lowercase and clean punctuation
   - **Keyword matching:**
     - Check if title contains any keywords from `keywords_seniority.csv`
     - If found, get keyword seniority score
   - **Taxonomy matching:**
     - Encode normalized title using embedding model
     - Find closest match in `standardized_job_titles.csv` using cosine similarity
     - Get taxonomy seniority score and department
   - **Combine scores:**
     - If keyword match exists: `predicted_seniority = max(keyword_score, taxonomy_score)`
     - If no keyword match: `predicted_seniority = taxonomy_score`
   - **Output:**
     - `standardized_job_title` - Best matching title from taxonomy
     - `department` - Department from matched taxonomy title
     - `predicted_seniority` - Final seniority score (0-7)

---

## Output

The algorithm outputs a CSV file with the following columns:
- `contact_id` - Original contact identifier
- `job_title` - Original job title
- `standardized_job_title` - Matched standardized title from taxonomy
- `department` - Department from matched taxonomy title
- `predicted_seniority` - Final seniority score (0-7)

---

## Notes

- The algorithm uses a similarity threshold of 0.3 for taxonomy matching to avoid poor matches
- All text normalization is case-insensitive
- The embedding model used is `intfloat/multilingual-e5-large` for multilingual support
- Seniority scores are integers from 0-7, where 7 is the highest (executive/C-level)

