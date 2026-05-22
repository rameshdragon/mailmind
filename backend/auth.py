import os
import json
from datetime import datetime, timedelta
from typing import Optional

from fastapi import HTTPException, Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow
from google.auth.transport.requests import Request as GoogleRequest
from jose import jwt, JWTError
from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("OAUTHLIB_RELAX_TOKEN_SCOPE", "1")

GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET")
GOOGLE_REDIRECT_URI = os.getenv("GOOGLE_REDIRECT_URI", "http://localhost:8000/auth/callback")
SECRET_KEY = os.getenv("SECRET_KEY", "changeme")
ALGORITHM = "HS256"
TOKEN_EXPIRE_HOURS = 24

SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "openid",
    "https://www.googleapis.com/auth/userinfo.email",
    "https://www.googleapis.com/auth/userinfo.profile",
]
REQUIRED_GOOGLE_SCOPES = {"https://www.googleapis.com/auth/gmail.readonly"}

CLIENT_CONFIG = {
    "web": {
        "client_id": GOOGLE_CLIENT_ID,
        "client_secret": GOOGLE_CLIENT_SECRET,
        "auth_uri": "https://accounts.google.com/o/oauth2/auth",
        "token_uri": "https://oauth2.googleapis.com/token",
        "redirect_uris": [GOOGLE_REDIRECT_URI],
    }
}


def create_oauth_flow() -> Flow:
    flow = Flow.from_client_config(
        CLIENT_CONFIG,
        scopes=SCOPES,
        redirect_uri=GOOGLE_REDIRECT_URI,
    )
    return flow


def get_authorization_url() -> tuple[str, str]:
    flow = create_oauth_flow()
    auth_url, state = flow.authorization_url(
        access_type="offline",
        include_granted_scopes="true",
        prompt="consent",
    )
    return auth_url, state


def exchange_code_for_tokens(code: str, state: str) -> dict:
    flow = create_oauth_flow()
    flow.fetch_token(code=code)
    credentials = flow.credentials
    granted_scopes = set(credentials.scopes or [])
    missing_scopes = REQUIRED_GOOGLE_SCOPES - granted_scopes

    if missing_scopes:
        missing = ", ".join(sorted(missing_scopes))
        granted = ", ".join(sorted(granted_scopes)) or "none"
        raise HTTPException(
            status_code=400,
            detail=(
                "Google login succeeded but Gmail permission was not granted. "
                f"Missing scope: {missing}. Granted scopes: {granted}. "
                "Enable Gmail API for this Google Cloud project, make sure the OAuth consent "
                "screen includes Gmail read access, add your account as a test user if the app "
                "is in testing mode, then remove the app from your Google account permissions "
                "and sign in again."
            ),
        )

    return {
        "token": credentials.token,
        "refresh_token": credentials.refresh_token,
        "token_uri": credentials.token_uri,
        "client_id": credentials.client_id,
        "client_secret": credentials.client_secret,
        "scopes": list(credentials.scopes) if credentials.scopes else SCOPES,
    }


def credentials_from_dict(creds_dict: dict) -> Credentials:
    return Credentials(
        token=creds_dict["token"],
        refresh_token=creds_dict.get("refresh_token"),
        token_uri=creds_dict.get("token_uri", "https://oauth2.googleapis.com/token"),
        client_id=creds_dict.get("client_id", GOOGLE_CLIENT_ID),
        client_secret=creds_dict.get("client_secret", GOOGLE_CLIENT_SECRET),
        scopes=creds_dict.get("scopes", SCOPES),
    )


def refresh_credentials_if_needed(creds: Credentials) -> Credentials:
    if creds.expired and creds.refresh_token:
        creds.refresh(GoogleRequest())
    return creds


def create_app_token(user_email: str, creds_dict: dict) -> str:
    payload = {
        "sub": user_email,
        "creds": json.dumps(creds_dict),
        "exp": datetime.utcnow() + timedelta(hours=TOKEN_EXPIRE_HOURS),
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def decode_app_token(token: str) -> dict:
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return payload
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid or expired token")


def get_credentials_from_request(request: Request) -> Credentials:
    token = request.cookies.get("app_token")
    if not token:
        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header[7:]
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    payload = decode_app_token(token)
    creds_dict = json.loads(payload["creds"])
    creds = credentials_from_dict(creds_dict)
    creds = refresh_credentials_if_needed(creds)
    return creds


def get_user_email_from_request(request: Request) -> str:
    token = request.cookies.get("app_token")
    if not token:
        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header[7:]
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    payload = decode_app_token(token)
    return payload["sub"]
