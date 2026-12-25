-- ==============================================================================
-- FinGuard AI — Least-Privilege Read-Only User for LangGraph Transaction Agent
-- Run as MySQL root AFTER running database/schema.sql.
-- Replace placeholder passwords before running in any non-local environment.
-- ==============================================================================

CREATE USER IF NOT EXISTS 'finguard_app'@'%' IDENTIFIED BY 'replace_with_strong_app_password';
GRANT SELECT, INSERT, UPDATE, DELETE, CREATE, ALTER, INDEX ON finguard_ai.* TO 'finguard_app'@'%';

-- Restricted read-only user strictly for the AI Transaction Agent.
-- Deliberately EXCLUDES users, refresh_tokens, password_reset_tokens, audit_logs, and all write/DDL rights.
CREATE USER IF NOT EXISTS 'finguard_agent_ro'@'%' IDENTIFIED BY 'replace_with_strong_readonly_password';
GRANT SELECT ON finguard_ai.transactions TO 'finguard_agent_ro'@'%';
GRANT SELECT ON finguard_ai.fraud_predictions TO 'finguard_agent_ro'@'%';
GRANT SELECT ON finguard_ai.fraud_alerts TO 'finguard_agent_ro'@'%';
GRANT SELECT ON finguard_ai.complaints TO 'finguard_agent_ro'@'%';

FLUSH PRIVILEGES;
