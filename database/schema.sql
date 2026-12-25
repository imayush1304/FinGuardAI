-- ==============================================================================
-- FinGuard AI — MySQL 8.0 Database Schema
-- Charset: utf8mb4 for full Unicode support (complaints, policy docs, reports)
-- Note: Uses public/synthetic data only. Never store real customer PII.
-- ==============================================================================

CREATE DATABASE IF NOT EXISTS finguard_ai
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE finguard_ai;

-- ------------------------------------------------------------------------------
-- 1. Identity, Auth & RBAC
-- ------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS users (
  id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  email VARCHAR(255) NOT NULL UNIQUE,
  full_name VARCHAR(150) NOT NULL,
  password_hash VARCHAR(255) NOT NULL,
  role ENUM('admin', 'analyst', 'viewer') NOT NULL DEFAULT 'analyst',
  is_active BOOLEAN NOT NULL DEFAULT TRUE,
  avatar_url VARCHAR(500) NULL,
  theme_preference ENUM('light', 'dark', 'system') NOT NULL DEFAULT 'dark',
  last_login_at DATETIME NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  INDEX idx_users_role (role),
  INDEX idx_users_active (is_active)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS refresh_tokens (
  id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  user_id BIGINT UNSIGNED NOT NULL,
  token_hash CHAR(64) NOT NULL UNIQUE,
  expires_at DATETIME NOT NULL,
  revoked_at DATETIME NULL,
  user_agent VARCHAR(255) NULL,
  ip_address VARCHAR(45) NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
  INDEX idx_refresh_user (user_id),
  INDEX idx_refresh_expires (expires_at)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS password_reset_tokens (
  id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  user_id BIGINT UNSIGNED NOT NULL,
  token_hash CHAR(64) NOT NULL UNIQUE,
  expires_at DATETIME NOT NULL,
  used_at DATETIME NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
  INDEX idx_reset_user (user_id)
) ENGINE=InnoDB;

-- ------------------------------------------------------------------------------
-- 2. ML Model Registry & Evaluation Tracking
-- ------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS ml_models (
  id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  name VARCHAR(100) NOT NULL,
  task_type ENUM('fraud_detection', 'complaint_nlp', 'rag_embedding', 'rl_policy') NOT NULL,
  algorithm VARCHAR(100) NOT NULL,
  version VARCHAR(50) NOT NULL,
  mlflow_run_id VARCHAR(100) NULL,
  artifact_path VARCHAR(500) NULL,
  metrics_json JSON NULL,
  hyperparams_json JSON NULL,
  is_active BOOLEAN NOT NULL DEFAULT FALSE,
  dataset_name VARCHAR(100) NOT NULL,
  trained_at DATETIME NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE KEY uq_model_version (name, version),
  INDEX idx_models_task_active (task_type, is_active)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS evaluation_runs (
  id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  model_id BIGINT UNSIGNED NULL,
  eval_type ENUM('ml', 'nlp', 'rag', 'agent', 'rl') NOT NULL,
  run_name VARCHAR(150) NOT NULL,
  mlflow_run_id VARCHAR(100) NULL,
  metrics_json JSON NOT NULL,
  latency_ms_p50 DECIMAL(10,3) NULL,
  latency_ms_p95 DECIMAL(10,3) NULL,
  token_usage_json JSON NULL,
  estimated_cost_usd DECIMAL(10,6) NULL,
  notes TEXT NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (model_id) REFERENCES ml_models(id) ON DELETE SET NULL,
  INDEX idx_eval_type_created (eval_type, created_at)
) ENGINE=InnoDB;

-- ------------------------------------------------------------------------------
-- 3. Transactions, Predictions & Alerts
-- ------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS transactions (
  id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  transaction_ref VARCHAR(64) NOT NULL UNIQUE,
  account_id VARCHAR(64) NOT NULL,
  counterparty_id VARCHAR(64) NULL,
  transaction_type ENUM('PAYMENT', 'TRANSFER', 'CASH_OUT', 'CASH_IN', 'DEBIT', 'CARD_PURCHASE') NOT NULL,
  category VARCHAR(80) NOT NULL DEFAULT 'general',
  amount DECIMAL(15,2) NOT NULL,
  currency CHAR(3) NOT NULL DEFAULT 'USD',
  old_balance_orig DECIMAL(15,2) NULL,
  new_balance_orig DECIMAL(15,2) NULL,
  old_balance_dest DECIMAL(15,2) NULL,
  new_balance_dest DECIMAL(15,2) NULL,
  merchant_country CHAR(2) NULL,
  device_channel ENUM('web', 'mobile', 'pos', 'atm', 'api') NOT NULL DEFAULT 'web',
  features_json JSON NULL,
  ground_truth_fraud BOOLEAN NULL,
  data_source ENUM('creditcard_public', 'paysim_public', 'synthetic_demo', 'manual_input') NOT NULL DEFAULT 'synthetic_demo',
  status ENUM('cleared', 'flagged', 'under_review', 'confirmed_fraud', 'false_positive') NOT NULL DEFAULT 'cleared',
  occurred_at DATETIME NOT NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  INDEX idx_txn_account_time (account_id, occurred_at),
  INDEX idx_txn_status_time (status, occurred_at),
  INDEX idx_txn_type (transaction_type),
  INDEX idx_txn_category (category),
  INDEX idx_txn_amount (amount),
  INDEX idx_txn_source (data_source)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS fraud_predictions (
  id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  transaction_id BIGINT UNSIGNED NOT NULL,
  model_id BIGINT UNSIGNED NULL,
  fraud_probability DECIMAL(6,5) NOT NULL,
  risk_score TINYINT UNSIGNED NOT NULL,
  risk_tier ENUM('low', 'medium', 'high', 'critical') NOT NULL,
  predicted_label BOOLEAN NOT NULL,
  threshold_used DECIMAL(4,3) NOT NULL,
  shap_values_json JSON NULL,
  inference_latency_ms DECIMAL(10,3) NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (transaction_id) REFERENCES transactions(id) ON DELETE CASCADE,
  FOREIGN KEY (model_id) REFERENCES ml_models(id) ON DELETE SET NULL,
  INDEX idx_pred_txn (transaction_id),
  INDEX idx_pred_tier_time (risk_tier, created_at),
  INDEX idx_pred_score (risk_score)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS fraud_alerts (
  id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  transaction_id BIGINT UNSIGNED NOT NULL,
  prediction_id BIGINT UNSIGNED NOT NULL,
  severity ENUM('medium', 'high', 'critical') NOT NULL,
  title VARCHAR(200) NOT NULL,
  summary TEXT NULL,
  status ENUM('open', 'acknowledged', 'investigating', 'resolved', 'dismissed') NOT NULL DEFAULT 'open',
  assigned_to BIGINT UNSIGNED NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  resolved_at DATETIME NULL,
  FOREIGN KEY (transaction_id) REFERENCES transactions(id) ON DELETE CASCADE,
  FOREIGN KEY (prediction_id) REFERENCES fraud_predictions(id) ON DELETE CASCADE,
  FOREIGN KEY (assigned_to) REFERENCES users(id) ON DELETE SET NULL,
  INDEX idx_alerts_status_sev (status, severity, created_at)
) ENGINE=InnoDB;

-- ------------------------------------------------------------------------------
-- 4. Customer Complaints (CFPB / DistilBERT NLP)
-- ------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS complaints (
  id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  complaint_ref VARCHAR(64) NOT NULL UNIQUE,
  transaction_id BIGINT UNSIGNED NULL,
  submitted_by BIGINT UNSIGNED NULL,
  narrative TEXT NOT NULL,
  predicted_category VARCHAR(120) NULL,
  confidence_score DECIMAL(6,5) NULL,
  class_probabilities_json JSON NULL,
  model_id BIGINT UNSIGNED NULL,
  data_source ENUM('cfpb_public', 'synthetic_demo', 'manual_input') NOT NULL DEFAULT 'manual_input',
  investigation_status ENUM('unassigned', 'queued', 'investigating', 'resolved') NOT NULL DEFAULT 'unassigned',
  inference_latency_ms DECIMAL(10,3) NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  FOREIGN KEY (transaction_id) REFERENCES transactions(id) ON DELETE SET NULL,
  FOREIGN KEY (submitted_by) REFERENCES users(id) ON DELETE SET NULL,
  FOREIGN KEY (model_id) REFERENCES ml_models(id) ON DELETE SET NULL,
  INDEX idx_complaints_category (predicted_category),
  INDEX idx_complaints_status (investigation_status),
  FULLTEXT INDEX ft_complaints_narrative (narrative)
) ENGINE=InnoDB;

-- ------------------------------------------------------------------------------
-- 5. Policy Documents & RAG Chat
-- ------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS documents (
  id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  title VARCHAR(255) NOT NULL,
  original_filename VARCHAR(255) NOT NULL,
  storage_path VARCHAR(500) NOT NULL,
  file_hash CHAR(64) NOT NULL UNIQUE,
  mime_type VARCHAR(100) NOT NULL,
  file_size_bytes BIGINT UNSIGNED NOT NULL,
  doc_type VARCHAR(80) NOT NULL DEFAULT 'policy',
  source_org VARCHAR(120) NULL,
  effective_year SMALLINT UNSIGNED NULL,
  chunk_strategy VARCHAR(60) NOT NULL DEFAULT 'recursive',
  chunk_size INT UNSIGNED NOT NULL DEFAULT 600,
  chunk_overlap INT UNSIGNED NOT NULL DEFAULT 100,
  chunk_count INT UNSIGNED NOT NULL DEFAULT 0,
  status ENUM('pending', 'processing', 'indexed', 'failed') NOT NULL DEFAULT 'pending',
  error_message TEXT NULL,
  uploaded_by BIGINT UNSIGNED NULL,
  indexed_at DATETIME NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (uploaded_by) REFERENCES users(id) ON DELETE SET NULL,
  INDEX idx_docs_status (status),
  INDEX idx_docs_type_year (doc_type, effective_year)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS document_chunks (
  id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  document_id BIGINT UNSIGNED NOT NULL,
  chunk_index INT UNSIGNED NOT NULL,
  faiss_vector_id BIGINT NULL,
  page_number INT UNSIGNED NULL,
  section_title VARCHAR(255) NULL,
  content TEXT NOT NULL,
  token_count INT UNSIGNED NULL,
  metadata_json JSON NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE,
  UNIQUE KEY uq_doc_chunk_idx (document_id, chunk_index),
  INDEX idx_chunk_faiss (faiss_vector_id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS chat_sessions (
  id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  user_id BIGINT UNSIGNED NOT NULL,
  title VARCHAR(200) NOT NULL DEFAULT 'New Policy Chat',
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
  INDEX idx_chat_user_updated (user_id, updated_at)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS chat_messages (
  id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  session_id BIGINT UNSIGNED NOT NULL,
  role ENUM('user', 'assistant', 'system') NOT NULL,
  content LONGTEXT NOT NULL,
  citations_json JSON NULL,
  retrieval_meta_json JSON NULL,
  prompt_tokens INT UNSIGNED NULL,
  completion_tokens INT UNSIGNED NULL,
  latency_ms DECIMAL(10,3) NULL,
  feedback ENUM('up', 'down') NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE,
  INDEX idx_msg_session_time (session_id, created_at)
) ENGINE=InnoDB;

-- ------------------------------------------------------------------------------
-- 6. Agentic AI Investigations & Human-in-the-Loop (HITL)
-- ------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS investigations (
  id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  case_ref VARCHAR(64) NOT NULL UNIQUE,
  transaction_id BIGINT UNSIGNED NOT NULL,
  complaint_id BIGINT UNSIGNED NULL,
  triggered_by BIGINT UNSIGNED NULL,
  assigned_to BIGINT UNSIGNED NULL,
  workflow_status ENUM('queued', 'running', 'awaiting_review', 'approved', 'escalated', 'dismissed', 'failed') NOT NULL DEFAULT 'queued',
  current_agent VARCHAR(80) NULL,
  fraud_probability DECIMAL(6,5) NULL,
  risk_tier ENUM('low', 'medium', 'high', 'critical') NULL,
  complaint_category VARCHAR(120) NULL,
  report_markdown LONGTEXT NULL,
  report_json JSON NULL,
  evidence_json JSON NULL,
  recommendation ENUM('monitor', 'request_verification', 'manual_hold_review', 'escalate_compliance', 'close_no_action') NULL,
  human_decision ENUM('approved_recommendation', 'escalated', 'overridden_dismissed') NULL,
  human_notes TEXT NULL,
  reviewed_by BIGINT UNSIGNED NULL,
  reviewed_at DATETIME NULL,
  total_latency_ms DECIMAL(10,3) NULL,
  total_tokens INT UNSIGNED NULL,
  estimated_cost_usd DECIMAL(10,6) NULL,
  started_at DATETIME NULL,
  completed_at DATETIME NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  FOREIGN KEY (transaction_id) REFERENCES transactions(id) ON DELETE CASCADE,
  FOREIGN KEY (complaint_id) REFERENCES complaints(id) ON DELETE SET NULL,
  FOREIGN KEY (triggered_by) REFERENCES users(id) ON DELETE SET NULL,
  FOREIGN KEY (assigned_to) REFERENCES users(id) ON DELETE SET NULL,
  FOREIGN KEY (reviewed_by) REFERENCES users(id) ON DELETE SET NULL,
  INDEX idx_inv_status_created (workflow_status, created_at),
  INDEX idx_inv_txn (transaction_id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS agent_execution_logs (
  id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  investigation_id BIGINT UNSIGNED NOT NULL,
  step_order INT UNSIGNED NOT NULL,
  agent_name VARCHAR(80) NOT NULL,
  tool_name VARCHAR(120) NULL,
  status ENUM('started', 'completed', 'retried', 'failed', 'skipped') NOT NULL,
  input_json JSON NULL,
  output_json JSON NULL,
  error_message TEXT NULL,
  duration_ms DECIMAL(10,3) NULL,
  token_count INT UNSIGNED NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (investigation_id) REFERENCES investigations(id) ON DELETE CASCADE,
  INDEX idx_agent_logs_inv_step (investigation_id, step_order)
) ENGINE=InnoDB;

-- ------------------------------------------------------------------------------
-- 7. Notifications, Settings & Audit Logs
-- ------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS notifications (
  id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  user_id BIGINT UNSIGNED NOT NULL,
  category ENUM('fraud_alert', 'investigation', 'document', 'model', 'system') NOT NULL,
  severity ENUM('info', 'warning', 'critical') NOT NULL DEFAULT 'info',
  title VARCHAR(200) NOT NULL,
  message TEXT NOT NULL,
  link_path VARCHAR(255) NULL,
  is_read BOOLEAN NOT NULL DEFAULT FALSE,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
  INDEX idx_notif_user_read (user_id, is_read, created_at)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS system_settings (
  setting_key VARCHAR(100) PRIMARY KEY,
  setting_value_json JSON NOT NULL,
  description VARCHAR(255) NULL,
  updated_by BIGINT UNSIGNED NULL,
  updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  FOREIGN KEY (updated_by) REFERENCES users(id) ON DELETE SET NULL
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS audit_logs (
  id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  user_id BIGINT UNSIGNED NULL,
  action VARCHAR(120) NOT NULL,
  resource_type VARCHAR(80) NOT NULL,
  resource_id VARCHAR(100) NULL,
  metadata_json JSON NULL,
  ip_address VARCHAR(45) NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL,
  INDEX idx_audit_action_time (action, created_at),
  INDEX idx_audit_user (user_id)
) ENGINE=InnoDB;

-- Default system configuration seed
INSERT INTO system_settings (setting_key, setting_value_json, description)
VALUES
  ('risk_thresholds', JSON_OBJECT('medium', 0.35, 'high', 0.70, 'critical', 0.88), 'Fraud probability thresholds for risk tiers'),
  ('active_rag_config', JSON_OBJECT('chunk_strategy', 'recursive', 'chunk_size', 600, 'chunk_overlap', 100, 'top_k', 5), 'Default RAG retrieval parameters')
ON DUPLICATE KEY UPDATE setting_key = setting_key;
