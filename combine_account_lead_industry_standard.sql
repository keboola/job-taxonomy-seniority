-- SQL query to combine account and lead data with industry information
-- For use in Keboola SQL transformation
-- This query CONCATENATES (UNION) account and lead data, not joins them
--
-- Columns returned:
-- 1. Id - Record ID (Account Id for account rows, Lead Id for lead rows)
--    Note: Not a primary key since account and lead IDs can overlap
-- 2. Industry - Industry field (from account table only, NULL for leads)
-- 3. Primary_Industry__c - Primary industry (from respective table)
-- 4. type - "account" for account rows, "lead" for lead rows (used to distinguish records)
-- 5. CreatedDate - Date when the record was created
--
-- INSTRUCTIONS FOR KEBOOLA:
-- 1. In Keboola SQL transformation, add these tables as inputs:
--    - Table: in_ex_salesforce_keboola_L0 / lead (alias it as "lead" or use default)
--    - Table: in_ex_salesforce_keboola_L0 / account (alias it as "account" or use default)
-- 2. Reference tables by their alias/name without schema prefix
-- 3. Keboola will automatically resolve the full table path
-- 4. This query creates a table named "data_lead_account" with the combined results
--    Using CREATE OR REPLACE so it works even if the table already exists
-- 5. Only includes records from the last 3 months (based on CreatedDate)

CREATE OR REPLACE TABLE "data_lead_account" AS

-- First part: Account data
SELECT 
    -- Id from account table
    "a"."Id" AS "Id",
    
    -- Industry from account table
    "a"."Industry" AS "Industry",
    
    -- Primary_Industry__c from account table
    "a"."Primary_Industry__c" AS "Primary_Industry__c",
    
    -- Type indicator
    'account' AS "type",
    
    -- Created date from account table
    "a"."CreatedDate" AS "CreatedDate"

FROM 
    "account" AS "a"

WHERE 
    "a"."IsDeleted" = 'false'
    -- Only include accounts created in the last 3 months
    AND "a"."CreatedDate" >= DATEADD(MONTH, -3, CURRENT_DATE())

UNION ALL

-- Second part: Lead data
SELECT 
    -- Id from lead table
    "l"."Id" AS "Id",
    
    -- Industry is NULL for leads (doesn't exist in lead table)
    NULL AS "Industry",
    
    -- Primary_Industry__c from lead table
    "l"."Primary_Industry__c" AS "Primary_Industry__c",
    
    -- Type indicator
    'lead' AS "type",
    
    -- Created date from lead table
    "l"."CreatedDate" AS "CreatedDate"

FROM 
    "lead" AS "l"

WHERE 
    "l"."IsDeleted" = 'false'
    -- Only include leads created in the last 3 months
    AND "l"."CreatedDate" >= DATEADD(MONTH, -3, CURRENT_DATE())

ORDER BY 
    "type", "Id";
