#!/usr/bin/env python3
"""
Analysis script to check the quality of job title standardization results.
Focuses on Czech job titles and overall match quality.
"""

import pandas as pd
import re
from collections import Counter

# Read the CSV file
df = pd.read_csv('data/keboola/contact_taxonomy_seniority.csv')

print("=" * 80)
print("JOB TITLE STANDARDIZATION ANALYSIS")
print("=" * 80)
print(f"\nTotal rows in dataset: {len(df):,}")
print(f"Rows with job titles: {df['job_title'].notna().sum():,}")
print(f"Rows with standardized titles: {df['Standardized_Job_Title__c'].notna().sum():,}")

# Find Czech job titles (containing Czech characters)
czech_chars = r'[áčďéěíňóřšťúůýžÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ]'
czech_mask = df['job_title'].astype(str).str.contains(czech_chars, na=False, regex=True)
czech_titles = df[czech_mask].copy()

print(f"\nCzech job titles found: {len(czech_titles):,}")

# Analyze Czech titles
print("\n" + "=" * 80)
print("CZECH JOB TITLES - DETAILED ANALYSIS")
print("=" * 80)

# Show problematic examples
print("\n--- Examples of Czech Job Titles and Their Standardizations ---\n")

problematic_examples = []
for idx, row in czech_titles.iterrows():
    original = str(row['job_title'])
    standardized = str(row['Standardized_Job_Title__c']) if pd.notna(row['Standardized_Job_Title__c']) else 'N/A'
    
    # Flag obviously wrong matches
    is_problematic = False
    
    # Check if standardized title seems unrelated
    if pd.notna(row['Standardized_Job_Title__c']):
        # Some heuristics for problematic matches
        original_lower = original.lower()
        standardized_lower = standardized.lower()
        
        # Check for common Czech executive titles that might be mismatched
        if any(word in original_lower for word in ['ředitel', 'jednatel', 'předseda', 'místopředseda']):
            if not any(word in standardized_lower for word in ['director', 'chief', 'president', 'executive', 'head', 'manager']):
                is_problematic = True
        
        # Check for finance/accounting titles
        if any(word in original_lower for word in ['účetní', 'finanční', 'cfo']):
            if not any(word in standardized_lower for word in ['account', 'finance', 'financial', 'cfo', 'controller']):
                is_problematic = True
        
        # Check for marketing titles
        if any(word in original_lower for word in ['marketing', 'marketingový']):
            if not any(word in standardized_lower for word in ['marketing']):
                is_problematic = True
    
    if is_problematic or len(problematic_examples) < 30:
        problematic_examples.append({
            'original': original,
            'standardized': standardized,
            'department': row['Standardized_Departments__c'],
            'seniority': row['Seniority__c'],
            'is_problematic': is_problematic
        })

# Sort by problematic flag
problematic_examples.sort(key=lambda x: (not x['is_problematic'], x['original']))

print(f"\nShowing {min(30, len(problematic_examples))} examples:\n")
for i, ex in enumerate(problematic_examples[:30], 1):
    flag = "⚠️ PROBLEMATIC" if ex['is_problematic'] else ""
    print(f"{i}. {flag}")
    print(f"   Original: {ex['original']}")
    print(f"   Standardized: {ex['standardized']}")
    print(f"   Department: {ex['department']}")
    print(f"   Seniority: {ex['seniority']}")
    print()

# Count problematic matches
problematic_count = sum(1 for ex in problematic_examples if ex['is_problematic'])
print(f"\nPotentially problematic Czech title matches: {problematic_count}")

# Analyze common Czech words and their translations
print("\n" + "=" * 80)
print("COMMON CZECH JOB TITLE WORDS AND THEIR STANDARDIZATIONS")
print("=" * 80)

czech_keywords = {
    'ředitel': 'director/manager',
    'jednatel': 'managing director/CEO',
    'předseda': 'chairman/president',
    'místopředseda': 'vice chairman/vice president',
    'manažer': 'manager',
    'účetní': 'accountant',
    'finanční': 'financial',
    'marketing': 'marketing',
    'vedoucí': 'head/manager',
    'specialista': 'specialist',
    'analytik': 'analyst'
}

for keyword, translation in czech_keywords.items():
    matches = czech_titles[czech_titles['job_title'].astype(str).str.contains(keyword, case=False, na=False, regex=False)]
    if len(matches) > 0:
        print(f"\n'{keyword}' ({translation}) - {len(matches)} occurrences:")
        # Show unique standardized titles for this keyword
        standardized_unique = matches['Standardized_Job_Title__c'].value_counts().head(5)
        for std_title, count in standardized_unique.items():
            if pd.notna(std_title):
                print(f"  → '{std_title}' ({count}x)")

# Overall statistics
print("\n" + "=" * 80)
print("OVERALL STATISTICS")
print("=" * 80)

# Check for empty standardizations
empty_standardized = df[df['Standardized_Job_Title__c'].isna() | (df['Standardized_Job_Title__c'] == '')]
print(f"\nRows with empty standardized titles: {len(empty_standardized):,}")
print(f"  (out of {len(df):,} total rows)")

# Check for rows where original title exists but standardized is empty
has_title_no_std = df[df['job_title'].notna() & (df['job_title'] != '') & 
                      (df['Standardized_Job_Title__c'].isna() | (df['Standardized_Job_Title__c'] == ''))]
print(f"Rows with job title but no standardization: {len(has_title_no_std):,}")

# Most common standardized titles
print("\nTop 20 most common standardized job titles:")
top_standardized = df['Standardized_Job_Title__c'].value_counts().head(20)
for title, count in top_standardized.items():
    if pd.notna(title):
        print(f"  {title}: {count:,}")

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)

