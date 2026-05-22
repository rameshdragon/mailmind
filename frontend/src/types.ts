export interface EmailSummary {
  id: string;
  thread_id: string;
  subject: string;
  sender: string;
  sender_email: string;
  date: string;
  snippet: string;
  category: string;
  sub_status: string; // Rejected | Offer | Interview | Assessment | Waiting | Action Required | Needs Review
  company: string;
  role: string;
  action_required: boolean;
  action_type?: string | null;
  primary_label: string;
  predicted_labels: string[];
  classification_scores: Record<string, number>;
  confidence: number;
  evidence_quote: string;
  needs_review: boolean;
  user_replied: boolean;
  is_read: boolean;
  labels: string[];
}

export interface EmailDetail extends EmailSummary {
  body_html?: string | null;
  body_text: string;
}

export interface StatsSummary {
  total?: number;
  job_sub?: Record<string, number>;
  unread?: number;
  action_required?: number;
  needs_review?: number;
}

export interface AuthUser {
  email: string;
  authenticated: boolean;
}

export interface EmailsResponse {
  emails: EmailSummary[];
  from_cache: boolean;
}

export interface SearchResponse {
  query: string;
  filter_applied: Record<string, unknown>;
  results: EmailSummary[];
  count: number;
}
