# Job Title Standardization Analysis Results

## Overview
Analysis of the `contact_taxonomy_seniority.csv` file to evaluate the quality of job title standardization, with special focus on Czech job titles.

## Key Findings

### 1. Critical Issues with Czech Job Titles

The model struggles significantly with Czech job titles, producing incorrect or inappropriate standardizations:

#### Examples of Problematic Czech Title Mappings:

| Original (Czech) | Standardized | Issue |
|-----------------|--------------|-------|
| `Jednatel` | `marketing team leader` | **CRITICAL**: "Jednatel" means "Managing Director" or "CEO" - completely wrong match |
| `Ředitel divize Státní poštovní služby` | `head of platform` | **CRITICAL**: "Director of State Postal Service Division" → wrong match |
| `Místopředseda Představenstva` | `vice president of data` | **CRITICAL**: "Vice Chairman of the Board" → completely wrong department |
| `Manažer` | `marketing team leader` | "Manager" (generic) → incorrectly assigned to marketing |
| `Ředitel` | `product manager` | "Director" → wrong level and department |
| `CFO, Finanční ředitel` | `finance manager` | "CFO, Financial Director" → downgraded to manager level |
| `CEO, generální ředitel` | `chief technology officer` | **CRITICAL**: CEO → CTO (completely wrong) |
| `Hlavní účetní` | `marketing team leader` | **CRITICAL**: "Chief Accountant" → wrong department entirely |
| `Personální ředitel` | `product manager` | "HR Director" → wrong department |
| `Vedoucí Oddělení` | `board member` | "Department Head" → wrong level |
| `finanční analytik` | `director of FP&A` | "Financial Analyst" → over-promoted to director level |
| `metodik účetnictví podílových fondů` | `director of research and development` | "Accounting Methodology Specialist for Mutual Funds" → completely wrong |
| `personální oddělení` | `chief marketing officer` | "HR Department" → completely wrong |

### 2. Common Czech Words and Their Translations

| Czech Word | English Translation | Occurrences | Common Standardization Issues |
|------------|---------------------|-------------|------------------------------|
| `ředitel` | director/manager | Multiple | Often matched to wrong departments or levels |
| `jednatel` | managing director/CEO | Multiple | Frequently matched to "marketing team leader" |
| `předseda` | chairman/president | Multiple | Sometimes matched correctly, sometimes wrong |
| `místopředseda` | vice chairman/vice president | Multiple | Often matched to wrong departments (e.g., "vice president of data") |
| `manažer` | manager | Multiple | Generic term causing incorrect department assignments |
| `účetní` | accountant | Multiple | Often matched to "marketing team leader" instead of finance |
| `finanční` | financial | Multiple | Sometimes correct, sometimes wrong department |
| `vedoucí` | head/manager | Multiple | Inconsistent level assignments |

### 3. Issues with English Job Titles

Even some English titles show problems:

| Original | Standardized | Issue |
|----------|--------------|-------|
| `Chief Financial Officer` | `chief marketing officer` | **CRITICAL**: CFO → CMO (appears multiple times) |
| `HR Manager` | `senior marketing manager` | Wrong department |
| `Graphic Designer` | `software engineer` | Completely different role |
| `Sds Training Assistance` | `chief data officer` | Nonsensical match |
| `Store Team Leader` | `marketing team leader` | Wrong department |

### 4. Root Causes

Based on the code analysis (`seniority_level_new.py`) and taxonomy review, the issues stem from:

1. **Missing Taxonomy Entries - CRITICAL**: 
   - **The taxonomy file does NOT contain "chief financial officer" or "CFO"**
   - This explains why 15+ CFO titles are being matched to "chief marketing officer" - it's the closest match in the embedding space
   - The taxonomy has: CMO, CTO, CIO, CAO, but NO CFO
   - This is a fundamental gap in the taxonomy that must be fixed

2. **Normalization Process**: The `normalize_title()` function removes punctuation and processes text, which may:
   - Remove or mishandle Czech diacritics
   - Break Czech words in unexpected ways
   - Lose semantic meaning during tokenization

3. **Embedding Model Limitations**: While `intfloat/multilingual-e5-large` is multilingual, it may:
   - Have weaker performance on Czech compared to English
   - Struggle with domain-specific job title terminology
   - Produce embeddings that don't align well with the English taxonomy

4. **Taxonomy Mismatch**: The taxonomy (`standardized_job_titles_preprocessed.csv`) is primarily in English, creating a semantic gap for Czech titles
   - Note: Line 12 contains "jednatel" but it's not being matched correctly, suggesting normalization issues

5. **No Translation Layer**: There's no explicit translation or Czech-to-English mapping step before matching

### 5. Statistics

From the grep search, found **49 rows** containing Czech characters in job titles.

### 6. Recommendations

#### **IMMEDIATE FIXES (Critical):**

1. **Add Missing Taxonomy Entries**:
   - **URGENT**: Add "chief financial officer" to the taxonomy (seniority: 7, department: Finance & Accounting)
   - Add "CFO" as an alias or ensure it maps correctly
   - Review taxonomy for other missing common executive titles

2. **Fix CFO → CMO Bug**:
   - This is affecting 15+ records and is a critical data quality issue
   - Add post-processing rule: if original contains "CFO" or "Chief Financial Officer", ensure standardized title is finance-related

#### **Medium-Term Improvements:**

3. **Add Czech-to-English Translation**: 
   - Implement a translation step for Czech job titles before normalization
   - Use a translation API or dictionary for common Czech job title terms
   - Create a mapping dictionary for common Czech job titles

4. **Improve Normalization for Czech**:
   - Preserve Czech characters during normalization (don't remove diacritics)
   - Add Czech-specific abbreviation expansion
   - Handle Czech grammatical cases better

5. **Add Czech Keywords**:
   - Extend `keywords_seniority.csv` with Czech equivalents:
     - `ředitel` → director level
     - `jednatel` → CEO/managing director level
     - `předseda` → chairman/president level
     - `účetní` → accountant level
     - `finanční` → finance department

6. **Taxonomy Enhancement**:
   - Add Czech job title variants to the taxonomy (e.g., "ředitel", "jednatel")
   - Include bilingual entries in the standardized titles
   - Note: "jednatel" exists in taxonomy (line 12) but isn't matching - investigate why

7. **Post-Processing Validation**:
   - Add validation rules to catch obvious mismatches:
     - CFO/Chief Financial Officer → must be Finance & Accounting
     - CEO/Chief Executive Officer → must be Executive C-Level
     - HR titles → must not be Marketing
     - Accountant titles → must be Finance & Accounting
   - Implement department consistency checks

8. **Manual Review Queue**:
   - Flag all Czech titles for manual review
   - Flag all CFO titles that were matched to CMO
   - Create a separate workflow for non-English titles

## Sample Problematic Records

Here are specific line numbers from the CSV with issues:

- Line 13: `Jednatel` → `marketing team leader`
- Line 37: `Ředitel divize Státní poštovní služby` → `head of platform`
- Line 38: `Chief Financial Officer` → `chief marketing officer`
- Line 64: `CIO, člen představenstva` → `chief information officer` (loses board member context)
- Line 82: `Místopředseda Představenstva` → `vice president of data`
- Line 90: `HR Manager` → `senior marketing manager`
- Line 107: `Chief Financial Officer` → `chief marketing officer`
- Line 172: `Chief Financial Officer` → `chief marketing officer`
- Line 259: `Manažer` → `marketing team leader`
- Line 521: `Ředitel` → `product manager`
- Line 605: `CFO, Finanční ředitel` → `finance manager`
- Line 823: `CEO, generální ředitel` → `chief technology officer`
- Line 1187: `Hlavní účetní` → `marketing team leader`
- Line 1710: `Personální ředitel` → `product manager`
- Line 1889: `hlavní účetní` → `marketing team leader`
- Line 1975: `Hlavní účetní` → `marketing team leader`
- Line 2229: `finanční analytik` → `director of FP&A` (over-promoted)
- Line 2301: `Manažer zaměstnaneckých vztahů, Lidské zdroje` → `marketing team leader` (HR Manager → Marketing)
- Line 3105: `hlavní účetní` → `marketing team leader`
- Line 3868: `personální oddělení` → `chief marketing officer` (HR Department → CMO)

## Conclusion

The standardization model performs reasonably well for English job titles but has significant issues with:
1. **Czech job titles** - High error rate, wrong departments, wrong levels
2. **Some English executive titles** - CFO being matched to CMO is a critical error
3. **Generic titles** - "Manager", "Director" without context get wrong departments

The multilingual model alone is insufficient. Additional preprocessing, translation, and validation layers are needed for production use, especially for Czech titles.

