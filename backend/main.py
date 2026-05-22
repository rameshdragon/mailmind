import os
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, Request, HTTPException, Query
from fastapi.responses import RedirectResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

from auth import (
    get_authorization_url,
    exchange_code_for_tokens,
    create_app_token,
    get_credentials_from_request,
    get_user_email_from_request,
    decode_app_token,
)
from gmail_service import fetch_all_emails, fetch_email_detail
from models import SearchQuery, EmailSummary
from search import natural_language_to_filter, apply_filter

load_dotenv()

app = FastAPI(title="MailMind API", version="3.0.0")

FRONTEND_URL = os.getenv("FRONTEND_URL", "http://localhost:3000")
FRONTEND_ORIGIN_REGEX = os.getenv(
    "FRONTEND_ORIGIN_REGEX",
    r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_URL, "null"],
    allow_origin_regex=FRONTEND_ORIGIN_REGEX,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_email_cache: dict[str, list[EmailSummary]] = {}
_cache_timestamps: dict[str, datetime] = {}
CACHE_TTL_MINUTES = 10


def get_cached(user_email: str) -> Optional[list[EmailSummary]]:
    if user_email not in _email_cache:
        return None
    age = (datetime.utcnow() - _cache_timestamps[user_email]).total_seconds() / 60
    return None if age > CACHE_TTL_MINUTES else _email_cache[user_email]


def set_cached(user_email: str, emails: list[EmailSummary]):
    _email_cache[user_email] = emails
    _cache_timestamps[user_email] = datetime.utcnow()


# ── Auth ──────────────────────────────────────────────────────────────────────

@app.get("/auth/login")
def login():
    auth_url, state = get_authorization_url()
    response = RedirectResponse(auth_url)
    response.set_cookie("oauth_state", state, httponly=True, samesite="lax", max_age=600)
    return response


@app.get("/auth/callback")
def oauth_callback(request: Request, code: str, state: str):
    stored_state = request.cookies.get("oauth_state")
    if stored_state and stored_state != state:
        raise HTTPException(status_code=400, detail="OAuth state mismatch")

    creds_dict = exchange_code_for_tokens(code, state)

    import httpx
    resp = httpx.get(
        "https://www.googleapis.com/oauth2/v2/userinfo",
        headers={"Authorization": f"Bearer {creds_dict['token']}"},
    )
    user_email = resp.json().get("email", "unknown@gmail.com")
    app_token  = create_app_token(user_email, creds_dict)

    response = RedirectResponse(f"{FRONTEND_URL}?auth=success&email={user_email}")
    response.set_cookie(
        "app_token", app_token,
        httponly=True, samesite="lax", max_age=86400, secure=False,
    )
    response.delete_cookie("oauth_state")
    return response


@app.get("/auth/me")
def get_current_user(request: Request):
    token = request.cookies.get("app_token")
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    payload = decode_app_token(token)
    return {"email": payload["sub"], "authenticated": True}


@app.post("/auth/logout")
def logout():
    response = JSONResponse({"message": "Logged out"})
    response.delete_cookie("app_token")
    return response


# ── Email endpoints ────────────────────────────────────────────────────────────

@app.get("/emails/stats/summary")
def get_stats(request: Request):
    credentials = get_credentials_from_request(request)
    user_email  = get_user_email_from_request(request)

    emails = get_cached(user_email)
    if emails is None:
        emails = fetch_all_emails(credentials)
        set_cached(user_email, emails)

    sub = lambda s: sum(1 for e in emails if e.sub_status == s)

    return {
        "total":          len(emails),
        "job_sub": {
            "Interview":       sub("Interview"),
            "Offer":           sub("Offer"),
            "Rejected":        sub("Rejected"),
            "Waiting":         sub("Waiting"),
            "Assessment":      sub("Assessment"),
            "Action Required": sub("Action Required"),
            "Needs Review":    sub("Needs Review"),
        },
        "unread":          sum(1 for e in emails if not e.is_read),
        "action_required": sum(1 for e in emails if e.action_required),
        "needs_review":    sum(1 for e in emails if e.needs_review),
    }


@app.get("/emails")
def get_emails(
    request: Request,
    refresh: bool = Query(False),
    max_results: int = Query(150, ge=1, le=500),
):
    credentials = get_credentials_from_request(request)
    user_email  = get_user_email_from_request(request)

    if not refresh:
        cached = get_cached(user_email)
        if cached is not None:
            return {"emails": [e.model_dump() for e in cached], "from_cache": True}

    emails = fetch_all_emails(credentials, max_results=max_results)
    set_cached(user_email, emails)
    return {"emails": [e.model_dump() for e in emails], "from_cache": False}


@app.get("/emails/{email_id}")
def get_email_detail(email_id: str, request: Request):
    credentials = get_credentials_from_request(request)
    detail = fetch_email_detail(credentials, email_id)
    return detail.model_dump()


@app.post("/search")
def search_emails(body: SearchQuery, request: Request):
    credentials = get_credentials_from_request(request)
    user_email  = get_user_email_from_request(request)

    emails = get_cached(user_email)
    if emails is None:
        emails = fetch_all_emails(credentials)
        set_cached(user_email, emails)

    search_filter = natural_language_to_filter(body.query)
    filtered = apply_filter(emails, search_filter)

    return {
        "query":          body.query,
        "filter_applied": search_filter.model_dump(),
        "results":        [e.model_dump() for e in filtered],
        "count":          len(filtered),
    }


@app.get("/")
def root():
    return {"message": "MailMind API v3", "docs": "/docs", "login": "/auth/login"}


@app.get("/health")
def health_check():
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat()}
