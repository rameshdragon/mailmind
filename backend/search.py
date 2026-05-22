from __future__ import annotations

import json
import os
import re
from datetime import datetime

from groq import Groq

from models import EmailSummary, SearchFilter

_client: Groq | None = None


def _groq() -> Groq:
    global _client
    if _client is None:
        _client = Groq(api_key=os.getenv("GROQ_API_KEY", ""))
    return _client


_SYSTEM = """
You convert natural language queries about job emails into a JSON filter.
Return ONLY valid JSON, no markdown.

Valid sub_statuses: Rejected, Offer, Interview, Assessment, Waiting, Action Required, Needs Review
""".strip()

_EXAMPLES = """
Examples:
- "rejected applications" -> {"sub_statuses": ["Rejected"]}
- "interviews" -> {"sub_statuses": ["Interview"]}
- "offers" -> {"sub_statuses": ["Offer"]}
- "waiting to hear back" -> {"sub_statuses": ["Waiting"]}
- "needs my attention" -> {"action_required": true}
- "microsoft" -> {"company": "Microsoft"}
- "unread" -> {"unread": true}
"""


def natural_language_to_filter(query: str) -> SearchFilter:
    prompt = (
        f"Convert this query to a JSON filter:\n{_EXAMPLES}\n\n"
        f"Today: {datetime.utcnow().strftime('%Y-%m-%d')}\n"
        f'Query: "{query}"\n\n'
        "Return JSON with keys: sub_statuses, company, action_required, unread, "
        "user_replied, date_from, date_to, keywords. Use null for unused keys."
    )
    try:
        resp = _groq().chat.completions.create(
            model="llama3-8b-8192",
            temperature=0.0,
            max_tokens=200,
            messages=[
                {"role": "system", "content": _SYSTEM},
                {"role": "user",   "content": prompt},
            ],
        )
        raw = resp.choices[0].message.content.strip()
        raw = re.sub(r'^```(?:json)?\s*', '', raw, flags=re.IGNORECASE)
        raw = re.sub(r'\s*```$', '', raw)
        return SearchFilter(**json.loads(raw))
    except Exception:
        keywords = [w for w in query.lower().split() if len(w) > 3]
        return SearchFilter(keywords=keywords or None)


def apply_filter(emails: list[EmailSummary], f: SearchFilter) -> list[EmailSummary]:
    result = emails

    if f.sub_statuses:
        subs = {s.lower() for s in f.sub_statuses}
        result = [e for e in result if e.sub_status.lower() in subs]

    if f.company:
        cl = f.company.lower()
        result = [
            e for e in result
            if cl in e.company.lower() or cl in e.sender.lower() or cl in e.sender_email.lower()
        ]

    if f.action_required is not None:
        result = [e for e in result if e.action_required == f.action_required]

    if f.unread is not None:
        result = [e for e in result if not e.is_read == f.unread]

    if f.user_replied is not None:
        result = [e for e in result if e.user_replied == f.user_replied]

    if f.date_from:
        try:
            df = datetime.strptime(f.date_from, "%Y-%m-%d")
            result = [e for e in result if e.date.replace(tzinfo=None) >= df]
        except Exception:
            pass

    if f.date_to:
        try:
            dt = datetime.strptime(f.date_to, "%Y-%m-%d")
            result = [e for e in result if e.date.replace(tzinfo=None) <= dt]
        except Exception:
            pass

    if f.keywords:
        def matches(e: EmailSummary) -> bool:
            text = f"{e.subject} {e.snippet} {e.company} {e.sender} {e.role}".lower()
            return any(kw.lower() in text for kw in f.keywords)
        result = [e for e in result if matches(e)]

    return result
