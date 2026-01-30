-- SQL query to combine account and lead data with industry information
-- For use in Keboola SQL transformation
-- This version uses the full table path with workspace schema
--
-- Columns returned:
-- 1. id_lead - Lead ID from the lead table
-- 2. id_account - Account ID (from converted account or NULL if not converted)
-- 3. Industry - Industry from account table (only available for converted leads)
-- 4. Primary_Industry__c - Primary industry (prefer account, fallback to lead)

SELECT 
    -- Lead ID from the lead table
    l.Id AS id_lead,
    
    -- Account ID - use account Id if joined, otherwise use ConvertedAccountId from lead
    COALESCE(a.Id, l.ConvertedAccountId) AS id_account,
    
    -- Industry from account table (only exists in account file)
    a.Industry AS Industry,
    
    -- Primary_Industry__c - prefer account value, fallback to lead value
    COALESCE(a.Primary_Industry__c, l.Primary_Industry__c) AS Primary_Industry__c

FROM 
    -- Lead table - using full path with workspace schema
    -- Adjust workspace schema (KBC_USE4_358) if yours is different
    "KBC_USE4_358"."in_ex_salesforce_keboola_L0"."lead" AS l
    
    -- Left join to account table - join on ConvertedAccountId = Account Id
    -- This ensures we get all leads, even if they're not converted
    LEFT JOIN "KBC_USE4_358"."in_ex_salesforce_keboola_L0"."account" AS a
        ON l.ConvertedAccountId = a.Id

-- Filter out deleted records
WHERE 
    l.IsDeleted = 'false'
    AND (a.IsDeleted IS NULL OR a.IsDeleted = 'false')

ORDER BY 
    l.Id;


