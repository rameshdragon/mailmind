from __future__ import annotations

import base64
import re
from datetime import datetime, timezone
from typing import Optional

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build

from models import EmailSummary, EmailDetail
from pipeline import (
    GMAIL_JOB_QUERY,
    clean_body,
    classify_job_email,
    extract_company,
    extract_role,
    status_to_sub_status,
)


def get_gmail_service(credentials: Credentials):
    return build("gmail", "v1", credentials=credentials)


def decode_body(payload: dict) -> tuple[str, Optional[str]]:
    plain, html = "", None

    def extract(parts):
        nonlocal plain, html
        for part in parts:
            mime = part.get("mimeType", "")
            data = part.get("body", {}).get("data", "")
            if mime == "text/plain" and data:
                plain += base64.urlsafe_b64decode(data).decode("utf-8", errors="replace")
            elif mime == "text/html" and data:
                html = base64.urlsafe_b64decode(data).decode("utf-8", errors="replace")
            elif "parts" in part:
                extract(part["parts"])

    mime = payload.get("mimeType", "")
    data = payload.get("body", {}).get("data", "")
    if mime == "text/plain" and data:
        plain = base64.urlsafe_b64decode(data).decode("utf-8", errors="replace")
    elif mime == "text/html" and data:
        html = base64.urlsafe_b64decode(data).decode("utf-8", errors="replace")
    elif "parts" in payload:
        extract(payload["parts"])

    return plain, html


def get_header(headers: list, name: str) -> str:
    for h in headers:
        if h["name"].lower() == name.lower():
            return h["value"]
    return ""


def parse_sender(sender_raw: str) -> tuple[str, str]:
    m = re.match(r'^"?([^"<]+)"?\s*<([^>]+)>', sender_raw)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    em = re.search(r'[\w.+-]+@[\w.-]+', sender_raw)
    if em:
        return em.group(), em.group()
    return sender_raw, sender_raw


def parse_date(date_str: str) -> datetime:
    from email.utils import parsedate_to_datetime
    try:
        parsed = parsedate_to_datetime(date_str)
        return parsed.astimezone(timezone.utc) if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    except Exception:
        return datetime.now(timezone.utc)


def _is_user_message(sender_email: str, user_email: str) -> bool:
    return user_email.lower() in sender_email.lower()


def _latest_employer_message(thread_messages: list[dict], user_email: str) -> dict | None:
    """Return the most recent message NOT sent by the user."""
    employer_msgs = [
        m for m in thread_messages
        if not _is_user_message(
            get_header(m.get("payload", {}).get("headers", []), "From"),
            user_email,
        )
    ]
    if not employer_msgs:
        return thread_messages[-1] if thread_messages else None
    return max(employer_msgs, key=lambda m: m.get("internalDate", "0"))


def _build_summary(
    msg: dict,
    thread_id: str,
    user_email: str,
    user_replied: bool,
) -> EmailSummary | None:
    try:
        payload   = msg.get("payload", {})
        headers   = payload.get("headers", [])
        label_ids = msg.get("labelIds", [])

        subject    = get_header(headers, "Subject") or "(no subject)"
        sender_raw = get_header(headers, "From")
        date_str   = get_header(headers, "Date")
        snippet    = msg.get("snippet", "")

        sender_name, sender_email = parse_sender(sender_raw)
        date      = parse_date(date_str)
        body_text, body_html = decode_body(payload)

        company = extract_company(sender_email)
        role    = extract_role(subject, body_text or snippet)
        is_read = "UNREAD" not in label_ids

        clf = classify_job_email(
            subject,
            sender_email,
            date.isoformat(),
            body_text or snippet,
            company=company,
            role=role,
        )

        # Filter out non-job emails entirely
        if clf["status"] == "NOT_JOB_APPLICATION":
            return None

        clean = clean_body(body_text or snippet)
        sub_status, action_required = status_to_sub_status(clf, clean)

        return EmailSummary(
            id=msg["id"],
            thread_id=thread_id,
            subject=subject,
            sender=sender_name,
            sender_email=sender_email,
            date=date,
            snippet=snippet,
            category="job",
            sub_status=sub_status,
            company=clf.get("company") or company,
            role=clf.get("role") or role,
            action_required=action_required,
            action_type=None,
            primary_label=clf["status"].lower(),
            predicted_labels=[clf["status"].lower()],
            classification_scores={"confidence": clf.get("confidence", 0.0)},
            confidence=clf.get("confidence", 0.0),
            evidence_quote=clf.get("evidence_quote", ""),
            needs_review=clf.get("needs_human_review", False),
            user_replied=user_replied,
            is_read=is_read,
            labels=label_ids,
        )
    except Exception:
        return None


def fetch_all_emails(credentials: Credentials, max_results: int = 300) -> list[EmailSummary]:
    service = get_gmail_service(credentials)
    profile = service.users().getProfile(userId="me").execute()
    user_email = profile.get("emailAddress", "")

    # Fetch threads directly (not messages) so max_results = unique conversations
    results = service.users().threads().list(
        userId="me",
        maxResults=max_results,
        q=GMAIL_JOB_QUERY,
    ).execute()

    thread_refs = results.get("threads", [])
    summaries: list[EmailSummary] = []

    for ref in thread_refs:
        thread_id = ref["id"]
        try:
            thread = service.users().threads().get(
                userId="me",
                id=thread_id,
                format="full",
            ).execute()
            thread_messages = thread.get("messages", [])

            user_replied = any(
                _is_user_message(
                    get_header(m.get("payload", {}).get("headers", []), "From"),
                    user_email,
                )
                for m in thread_messages
            )

            target_msg = _latest_employer_message(thread_messages, user_email)
            if not target_msg:
                continue

            summary = _build_summary(target_msg, thread_id, user_email, user_replied)
            if summary:
                summaries.append(summary)

        except Exception:
            continue

    return sorted(summaries, key=lambda x: x.date, reverse=True)


def fetch_email_detail(credentials: Credentials, email_id: str) -> EmailDetail:
    service = get_gmail_service(credentials)
    profile = service.users().getProfile(userId="me").execute()
    user_email = profile.get("emailAddress", "")

    msg = service.users().messages().get(
        userId="me",
        id=email_id,
        format="full",
    ).execute()

    thread_id = msg.get("threadId", email_id)
    payload   = msg.get("payload", {})
    headers   = payload.get("headers", [])
    label_ids = msg.get("labelIds", [])

    subject    = get_header(headers, "Subject") or "(no subject)"
    sender_raw = get_header(headers, "From")
    date_str   = get_header(headers, "Date")
    snippet    = msg.get("snippet", "")

    sender_name, sender_email = parse_sender(sender_raw)
    date      = parse_date(date_str)
    body_text, body_html = decode_body(payload)

    company = extract_company(sender_email)
    role    = extract_role(subject, body_text or snippet)
    is_read = "UNREAD" not in label_ids

    try:
        thread = service.users().threads().get(
            userId="me", id=thread_id, format="metadata"
        ).execute()
        user_replied = any(
            _is_user_message(
                get_header(m.get("payload", {}).get("headers", []), "From"),
                user_email,
            )
            for m in thread.get("messages", [])
        )
    except Exception:
        user_replied = False

    clf = classify_job_email(
        subject,
        sender_email,
        date.isoformat(),
        body_text or snippet,
        company=company,
        role=role,
    )

    clean = clean_body(body_text or snippet)
    sub_status, action_required = status_to_sub_status(clf, clean)

    return EmailDetail(
        id=msg["id"],
        thread_id=thread_id,
        subject=subject,
        sender=sender_name,
        sender_email=sender_email,
        date=date,
        snippet=snippet,
        category="job",
        sub_status=sub_status,
        company=clf.get("company") or company,
        role=clf.get("role") or role,
        action_required=action_required,
        action_type=None,
        primary_label=clf["status"].lower(),
        predicted_labels=[clf["status"].lower()],
        classification_scores={"confidence": clf.get("confidence", 0.0)},
        confidence=clf.get("confidence", 0.0),
        evidence_quote=clf.get("evidence_quote", ""),
        needs_review=clf.get("needs_human_review", False),
        user_replied=user_replied,
        is_read=is_read,
        labels=label_ids,
        body_text=body_text or snippet,
        body_html=body_html,
    )
