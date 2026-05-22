from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


class EmailSummary(BaseModel):
    id: str
    thread_id: str
    subject: str
    sender: str
    sender_email: str
    date: datetime
    snippet: str
    category: str       # always "job" in this app
    sub_status: str     # Rejected | Offer | Interview | Assessment | Waiting | Action Required | Needs Review
    company: str = "Unknown"
    role: str = "Unknown"
    action_required: bool = False
    action_type: Optional[str] = None
    primary_label: str = "in_progress"
    predicted_labels: list[str] = Field(default_factory=list)
    classification_scores: dict[str, float] = Field(default_factory=dict)
    # New pipeline fields
    confidence: float = 0.0
    evidence_quote: str = ""
    needs_review: bool = False
    user_replied: bool = False
    is_read: bool = True
    labels: list[str] = Field(default_factory=list)


class EmailDetail(EmailSummary):
    body_html: Optional[str] = None
    body_text: str = ""


class SearchQuery(BaseModel):
    query: str


class SearchFilter(BaseModel):
    sub_statuses: Optional[list[str]] = None
    company: Optional[str] = None
    action_required: Optional[bool] = None
    unread: Optional[bool] = None
    user_replied: Optional[bool] = None
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    keywords: Optional[list[str]] = None


class AuthToken(BaseModel):
    access_token: str
    token_type: str = "bearer"
