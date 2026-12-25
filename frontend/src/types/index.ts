export type UserRole = 'admin' | 'analyst' | 'viewer';

export interface UserProfile {
  id: number;
  email: string;
  full_name: string;
  role: UserRole;
  theme_preference?: 'light' | 'dark' | 'system';
  avatar_url?: string | null;
}

export interface AuthSessionResponse {
  access_token: string;
  refresh_token: string;
  token_type: string;
  expires_at: number;
  user: UserProfile;
}

export type RiskTier = 'low' | 'medium' | 'high' | 'critical';

export interface ShapDriver {
  feature: string;
  shap_value: number;
  direction: 'increases_risk' | 'decreases_risk';
}

export interface FraudPrediction {
  fraud_probability: number;
  risk_score: number;
  risk_tier: RiskTier;
  predicted_label: number;
  threshold_used: number;
  model_name: string;
  explanation_method?: string;
  data_source: string;
  inference_latency_ms: number;
  shap_top_drivers: ShapDriver[];
  transaction_id?: number;
  transaction_ref?: string | null;
  alert_id?: number | null;
  auto_blocked?: boolean;
}

export interface Citation {
  index: number;
  doc_id: string;
  title: string;
  source_filename: string;
  section_title: string;
  page_number: number;
  score: number;
  excerpt: string;
  doc_type?: string;
  effective_year?: number | null;
}

export interface AgentTraceStep {
  step_order: number;
  agent_name: string;
  tool_name: string | null;
  status: 'started' | 'completed' | 'retried' | 'failed' | 'skipped';
  duration_ms: number;
  token_count: number;
  input_summary?: Record<string, unknown>;
  output_summary?: Record<string, unknown>;
  error_message?: string | null;
}
