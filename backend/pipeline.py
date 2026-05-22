"""
Job email classification pipeline.

Step 1: clean_body()            – strip quoted replies, signatures, unsubscribe text
Step 2: deterministic_classify() – fast regex rules, no LLM call
Step 3: llm_classify()          – Groq LLM only for cases the rules cannot resolve

Statuses: REJECTED | WAITING | OFFERED | NOT_JOB_APPLICATION | NEEDS_REVIEW
"""

from __future__ import annotations

import json
import os
import re
import textwrap

from groq import Groq

# ---------------------------------------------------------------------------
# Gmail prefilter query – narrows the inbox to job-related email only
# ---------------------------------------------------------------------------

GMAIL_JOB_QUERY = (
    'subject:(application OR interview OR offer OR recruiting OR hiring OR '
    '"thank you for applying" OR "we received your application" OR candidacy '
    'OR candidate OR "job opportunity" OR "next steps" OR "application status" '
    'OR assessment OR "phone screen" OR onboarding OR "offer letter") '
    'OR from:(greenhouse.io OR lever.co OR workday.com OR icims.com OR '
    'smartrecruiters.com OR taleo.net OR workable.com OR ashbyhq.com OR '
    'breezy.hr OR bamboohr.com OR recruiting@ OR talent@ OR careers@ OR jobs@)'
)

# ---------------------------------------------------------------------------
# Step 1 – Email body cleaning
# ---------------------------------------------------------------------------

_QUOTE_LEAD   = re.compile(r'^>+.*$', re.MULTILINE)
_ON_WROTE     = re.compile(r'\nOn\s.{0,120}wrote:\s*\n.*', re.DOTALL | re.IGNORECASE)
_SIG_DASHES   = re.compile(r'\n[-_]{2,}.*', re.DOTALL)
_UNSUB_ANCHOR = re.compile(
    r'(unsubscribe|manage your email preferences|manage preferences|'
    r'opt.out|view in browser|privacy policy|terms of service|'
    r'copyright \d{4}|all rights reserved|\[unsubscribe\])',
    re.IGNORECASE,
)
_BLANK_LINES  = re.compile(r'\n{3,}')
_HTML_TAGS    = re.compile(r'<[^>]+>')


def clean_body(text: str) -> str:
    """Return only the freshest, meaningful content from an email body."""
    if not text:
        return ""
    text = _HTML_TAGS.sub(' ', text)
    text = _QUOTE_LEAD.sub('', text)
    text = _ON_WROTE.sub('', text)
    text = _SIG_DASHES.sub('', text)
    m = _UNSUB_ANCHOR.search(text)
    if m and m.start() > 150:
        text = text[:m.start()]
    text = _BLANK_LINES.sub('\n\n', text)
    return text.strip()


# ---------------------------------------------------------------------------
# Step 2 – Deterministic regex rules
# Each entry is (compiled_pattern, confidence_score).
# Rejection always beats other signals when confident.
# ---------------------------------------------------------------------------

_REJECTION: list[tuple[re.Pattern, float]] = [
    # "moving forward" with OTHER people — rejection
    (re.compile(r'moving forward with other candidates',               re.I), 0.98),
    (re.compile(r'moving forward with another candidate',              re.I), 0.98),
    (re.compile(r'move forward with other candidates',                 re.I), 0.97),
    (re.compile(r'decided to move forward with other',                 re.I), 0.97),
    (re.compile(r'chosen to move forward with other',                  re.I), 0.97),
    (re.compile(r'going to move forward with other',                   re.I), 0.96),
    (re.compile(r'opted to move forward with other',                   re.I), 0.96),
    # "not moving forward" with YOU — rejection
    (re.compile(r'will not be moving forward',                         re.I), 0.98),
    (re.compile(r"won't be moving forward",                            re.I), 0.98),
    (re.compile(r'not moving forward with your (application|candidacy)',re.I), 0.98),
    (re.compile(r'have decided not to move forward',                   re.I), 0.97),
    (re.compile(r'decided not to move forward',                        re.I), 0.96),
    (re.compile(r'unable to move forward with your',                   re.I), 0.96),
    (re.compile(r'cannot move forward with your',                      re.I), 0.96),
    # "not selected"
    (re.compile(r'you (were|are) not selected',                        re.I), 0.98),
    (re.compile(r'not selected for (this|the) (role|position|opportunity)', re.I), 0.98),
    (re.compile(r'not selected for further consideration',             re.I), 0.98),
    # "pursue / go with other"
    (re.compile(r'decided to pursue other candidates',                 re.I), 0.97),
    (re.compile(r'pursuing other candidates',                          re.I), 0.96),
    (re.compile(r'pursue other applicants',                            re.I), 0.96),
    (re.compile(r'chosen another candidate',                           re.I), 0.96),
    (re.compile(r'selected another candidate',                         re.I), 0.96),
    (re.compile(r'gone with another candidate',                        re.I), 0.96),
    (re.compile(r'going with another candidate',                       re.I), 0.96),
    (re.compile(r'decided to go with another',                         re.I), 0.95),
    # "position filled"
    (re.compile(r'position has been filled',                           re.I), 0.96),
    (re.compile(r'role has been filled',                               re.I), 0.96),
    (re.compile(r'have filled the position',                           re.I), 0.95),
    # "unable / cannot offer"
    (re.compile(r'unable to offer you',                                re.I), 0.96),
    (re.compile(r'cannot offer you',                                   re.I), 0.96),
    (re.compile(r'not able to offer you',                              re.I), 0.96),
    (re.compile(r'not in a position to offer',                         re.I), 0.94),
    # "regret"
    (re.compile(r'regret to inform you',                               re.I), 0.95),
    (re.compile(r'regret to (let you know|say) that',                  re.I), 0.95),
    # "application / candidacy unsuccessful"
    (re.compile(r'(application|candidacy) (has been|was) (declined|rejected|unsuccessful)', re.I), 0.97),
    (re.compile(r'application (was|has been) not (chosen|successful|selected)', re.I), 0.97),
    (re.compile(r'not (be )?advancing your (application|candidacy)',   re.I), 0.96),
    # "not proceeding"
    (re.compile(r'will not be proceeding',                             re.I), 0.96),
    (re.compile(r"won't be proceeding",                                re.I), 0.96),
    (re.compile(r'not (be )?proceeding with your (application|candidacy)', re.I), 0.97),
    # "no longer considering"
    (re.compile(r'no longer (considering|moving forward with|proceeding with)', re.I), 0.95),
    # direction / fit
    (re.compile(r'going in a different direction',                     re.I), 0.91),
    (re.compile(r'decided to go in another direction',                 re.I), 0.91),
    (re.compile(r'moving in a different direction',                    re.I), 0.91),
    (re.compile(r'not (a|the) (right|good|strong|ideal) fit',         re.I), 0.90),
    (re.compile(r'not a fit for (this|our)',                           re.I), 0.90),
    # "unfortunately" only when combined with rejection context
    (re.compile(
        r'unfortunately.{0,80}(not moving|will not|decided not|unable|cannot|'
        r'not selected|not chosen|not proceed|not advance)',
        re.I), 0.88),
    # "after careful consideration/review" + rejection
    (re.compile(
        r'after (careful|thorough|much) (consideration|review).{0,100}'
        r'(not|unable|cannot|decided not|will not)',
        re.I), 0.87),
    # high-volume boilerplate + rejection
    (re.compile(
        r'high volume of applications.{0,150}(not|unable|will not|cannot)',
        re.I), 0.86),
]

_OFFER: list[tuple[re.Pattern, float]] = [
    (re.compile(r"we('re| are) pleased to (offer|extend)",            re.I), 0.99),
    (re.compile(r'pleased to extend (you )?(an|a formal) offer',      re.I), 0.99),
    (re.compile(r'would like to (offer you|extend an offer)',          re.I), 0.98),
    (re.compile(r'we are offering you',                                re.I), 0.98),
    (re.compile(r"we('d| would) like to offer you",                   re.I), 0.97),
    (re.compile(r'(attached|enclosed).{0,40}offer letter',            re.I), 0.99),
    (re.compile(r'offer letter.{0,40}(attached|enclosed|review|sign)',re.I), 0.99),
    (re.compile(r'(review|sign).{0,30}offer letter',                  re.I), 0.98),
    (re.compile(r'offer of employment',                                re.I), 0.98),
    (re.compile(r'extend (you )?(an|a formal) offer',                 re.I), 0.97),
    (re.compile(r'formal (job |employment )?offer',                   re.I), 0.94),
    (re.compile(r'(please )?(accept|sign|decline).{0,30}offer',       re.I), 0.93),
    (re.compile(r'acceptance deadline',                                re.I), 0.93),
    (re.compile(r'start date.{0,60}(salary|compensation|accept|confirm)', re.I), 0.91),
    (re.compile(r'compensation.{0,60}(package|accept|sign)',          re.I), 0.89),
]

_WAITING: list[tuple[re.Pattern, float]] = [
    (re.compile(r'(we have |we.ve )?received your application',        re.I), 0.93),
    (re.compile(r'thank you for (applying|your application|your interest in applying)', re.I), 0.87),
    (re.compile(r'application (is )?under review',                     re.I), 0.93),
    (re.compile(r'currently reviewing (your )?(application|candidates|profile)', re.I), 0.92),
    # interview / scheduling
    (re.compile(r'(schedule|book).{0,30}(an? )?(interview|call|meeting|screen|chat)', re.I), 0.94),
    (re.compile(r'(interview|phone screen|video call).{0,20}(invitation|scheduled|confirmed)', re.I), 0.94),
    (re.compile(r'invite you (to )?interview',                         re.I), 0.94),
    (re.compile(r'(we.{0,10})?would like to (speak|connect|chat|talk) with you', re.I), 0.89),
    (re.compile(r'please (confirm|select|share).{0,40}(availability|time slot|convenient time)', re.I), 0.91),
    # assessment
    (re.compile(r'(coding |technical |online )?(assessment|challenge|test|assignment).{0,50}(complete|submit|take|link|below)', re.I), 0.93),
    (re.compile(r'(hackerrank|codility|codesignal|testgorilla|pymetrics|hirevu|glider)', re.I), 0.95),
    # progress signals
    (re.compile(r'next (round|step|stage)',                            re.I), 0.88),
    (re.compile(r"we('ll| will) (be in touch|get back to you|reach out)", re.I), 0.88),
    (re.compile(r'moving forward with your (application|candidacy)',   re.I), 0.91),
    (re.compile(r'(you have been |you.ve been )?shortlisted',          re.I), 0.92),
    (re.compile(r'still reviewing|in the (review|screening) process',  re.I), 0.90),
    (re.compile(r'background (check|verification)',                    re.I), 0.89),
    (re.compile(r'reference (check|letters?)',                         re.I), 0.87),
    # recruiter outreach
    (re.compile(r'(recruiter|hiring manager).{0,40}(would like|wants|reaching out) to (connect|talk|speak|chat|discuss)', re.I), 0.91),
]

_NOT_JOB: list[tuple[re.Pattern, float]] = [
    # "15 new Software Engineer jobs near you" / "5 jobs match your profile"
    (re.compile(r'\d+\s+(?:[\w\s]{0,30}?)jobs?\s+(?:near|for|match|were posted|available)', re.I), 0.96),
    # job alert / digest / newsletter signals
    (re.compile(r'(new |top |daily |weekly )?(job|career) (alert|recommendation|suggestion|listing|digest)s?', re.I), 0.94),
    (re.compile(r'jobs? (matching|based on|tailored to|you might like|near you)', re.I), 0.95),
    (re.compile(r'(explore|browse|view|apply to) (open |available )?roles?', re.I), 0.88),
    (re.compile(r'unsubscribe from (job alerts|these emails|email notifications)', re.I), 0.97),
    (re.compile(r'(linkedin|indeed|glassdoor|ziprecruiter).{0,60}(recommended|suggested|alert|digest)', re.I), 0.92),
    # purely promotional job-board blasts
    (re.compile(r'new jobs? posted (today|this week)', re.I), 0.95),
    (re.compile(r'(apply now|apply today).{0,60}(new jobs|open roles|opportunities near)', re.I), 0.90),
]


def _best_match(patterns: list[tuple[re.Pattern, float]], text: str) -> tuple[float, str]:
    best_conf, best_quote = 0.0, ""
    for pat, conf in patterns:
        m = pat.search(text)
        if m and conf > best_conf:
            best_conf, best_quote = conf, m.group(0).strip()
    return best_conf, best_quote


def deterministic_classify(text: str) -> dict | None:
    """
    Return a result dict when confidence >= 0.85, else None (ambiguous → LLM).
    Rejection always beats other signals.
    """
    rej_conf,  rej_quote  = _best_match(_REJECTION, text)
    off_conf,  off_quote  = _best_match(_OFFER,     text)
    wait_conf, wait_quote = _best_match(_WAITING,   text)
    nj_conf,   nj_quote   = _best_match(_NOT_JOB,   text)

    if rej_conf >= 0.85:
        return {
            "status": "REJECTED",
            "confidence": round(rej_conf, 2),
            "evidence_quote": rej_quote,
            "reason": "Strong rejection phrase matched by deterministic rule.",
            "needs_human_review": False,
        }

    if nj_conf >= 0.90:
        return {
            "status": "NOT_JOB_APPLICATION",
            "confidence": round(nj_conf, 2),
            "evidence_quote": nj_quote,
            "reason": "Job alert or newsletter, not a response to an application.",
            "needs_human_review": False,
        }

    if off_conf >= 0.85:
        return {
            "status": "OFFERED",
            "confidence": round(off_conf, 2),
            "evidence_quote": off_quote,
            "reason": "Strong offer phrase matched by deterministic rule.",
            "needs_human_review": False,
        }

    if wait_conf >= 0.85:
        return {
            "status": "WAITING",
            "confidence": round(wait_conf, 2),
            "evidence_quote": wait_quote,
            "reason": "Active-process phrase matched by deterministic rule.",
            "needs_human_review": False,
        }

    return None  # send to LLM


# ---------------------------------------------------------------------------
# Step 3 – LLM classification (Groq) for ambiguous cases
# ---------------------------------------------------------------------------

_GROQ_CLIENT: Groq | None = None

_SYSTEM_PROMPT = textwrap.dedent("""
You are a high-precision job application email classifier.

Your job is to classify one Gmail email into the candidate's current application status.

Be conservative. Do not guess. Do not mark OFFERED unless there is explicit evidence of an actual job offer. Do not mark WAITING if the latest meaningful message clearly rejects the candidate.

Allowed statuses:
1. REJECTED   – candidate not selected, not moving forward, role filled, application declined
2. WAITING    – application active, pending, interview invite, assessment, scheduling, next steps
3. OFFERED    – explicit job/internship offer with offer letter, compensation, or acceptance deadline
4. NOT_JOB_APPLICATION – job alert, newsletter, recruiter spam not tied to an application
5. NEEDS_REVIEW – ambiguous, contradictory, or insufficient evidence

OFFERED is NOT: interview invite, recruiter call, "next steps", "we'd like to move forward with an interview", generic positive language.
WAITING IS: application confirmation, under review, interview invite, assessment request, background check, "shortlisted", "next round".

Precedence:
1. Latest employer message clearly rejects => REJECTED
2. Latest message clearly extends an actual offer => OFFERED
3. Latest message keeps process active => WAITING
4. Job alert / newsletter => NOT_JOB_APPLICATION
5. Else => NEEDS_REVIEW

Rules:
- Never infer an offer from positive language alone.
- Never infer rejection from silence.
- Weak evidence => NEEDS_REVIEW.
- Return ONLY valid JSON. No markdown. No text outside the JSON.

Output schema (return exactly this, with real values filled in):
{
  "status": "REJECTED | WAITING | OFFERED | NOT_JOB_APPLICATION | NEEDS_REVIEW",
  "confidence": 0.0,
  "company": null,
  "role": null,
  "evidence_quote": "",
  "reason": "",
  "needs_human_review": false
}

Confidence guide:
0.90-1.00 explicit phrase proves the status
0.70-0.89 strong but slightly indirect evidence
0.50-0.69 weak/ambiguous evidence (consider NEEDS_REVIEW)
below 0.50 use NEEDS_REVIEW
""").strip()


def llm_classify(subject: str, sender: str, date: str, body: str) -> dict:
    global _GROQ_CLIENT
    if _GROQ_CLIENT is None:
        _GROQ_CLIENT = Groq(api_key=os.getenv("GROQ_API_KEY", ""))

    email_json = json.dumps({
        "email_subject": subject,
        "sender": sender,
        "date": date,
        "cleaned_body": body[:3000],
    }, ensure_ascii=False)

    try:
        resp = _GROQ_CLIENT.chat.completions.create(
            model="llama-3.3-70b-versatile",
            temperature=0.0,
            max_tokens=400,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user",   "content": f"Classify this email:\n{email_json}"},
            ],
        )
        raw = resp.choices[0].message.content.strip()
        raw = re.sub(r'^```(?:json)?\s*', '', raw, flags=re.IGNORECASE)
        raw = re.sub(r'\s*```$', '', raw)
        result = json.loads(raw)
        valid = {"REJECTED", "WAITING", "OFFERED", "NOT_JOB_APPLICATION", "NEEDS_REVIEW"}
        if result.get("status") not in valid:
            result["status"] = "NEEDS_REVIEW"
        result.setdefault("confidence", 0.5)
        result.setdefault("evidence_quote", "")
        result.setdefault("reason", "LLM classification")
        result.setdefault("company", None)
        result.setdefault("role", None)
        result["needs_human_review"] = result.get("needs_human_review", False) or result["confidence"] < 0.70
        return result
    except Exception as exc:
        return {
            "status": "NEEDS_REVIEW",
            "confidence": 0.0,
            "company": None,
            "role": None,
            "evidence_quote": "",
            "reason": f"LLM error: {exc}",
            "needs_human_review": True,
        }


# ---------------------------------------------------------------------------
# Helper: company and role extraction
# ---------------------------------------------------------------------------

_PERSONAL_DOMAINS = {
    "gmail.com", "yahoo.com", "outlook.com", "hotmail.com",
    "icloud.com", "proton.me", "protonmail.com",
}
_IGNORED_STEMS = {
    "mail", "noreply", "no-reply", "notifications", "updates",
    "donotreply", "do-not-reply", "info", "support", "hello",
}


def extract_company(sender_email: str) -> str:
    domain = sender_email.split("@")[-1].lower().strip()
    if not domain:
        return "Unknown"
    parts = domain.split(".")
    stem = parts[0]
    if stem in _IGNORED_STEMS and len(parts) >= 2:
        stem = parts[-2]   # e.g. "mail.microsoft.com" → "microsoft"
    if stem in _IGNORED_STEMS or stem in _PERSONAL_DOMAINS:
        return "Unknown"
    return stem.replace("-", " ").replace("_", " ").title()


_ROLE_PATTERNS = [
    re.compile(
        r'(?:for the|for|re:|regarding)(?: the)? ([A-Z][A-Za-z/& -]{2,50}?)'
        r'\s*(?:role|position|opportunity|job|opening)',
        re.IGNORECASE,
    ),
    re.compile(
        r'(?:role|position|opportunity|opening|job)(?:\s+of\s+|\s+for\s+|\s*[:\-]\s*)'
        r'([A-Z][A-Za-z/& -]{2,50})',
        re.IGNORECASE,
    ),
    re.compile(
        r'application for(?: the)? ([A-Z][A-Za-z/& -]{2,50}?)(?:\s+role|\s+position|$|,)',
        re.IGNORECASE,
    ),
    re.compile(
        r'\b((?:Senior|Junior|Staff|Principal|Lead|Director|VP of|Head of)?'
        r'\s*(?:Software|Data|ML|AI|Machine Learning|Frontend|Backend|Full.?Stack|'
        r'DevOps|Cloud|Platform|Site Reliability|Product|Project|Program|'
        r'Research|Applied|Embedded|Security|QA|Test)\s*'
        r'(?:Engineer|Developer|Scientist|Manager|Designer|Analyst|Architect|'
        r'Specialist|Researcher|Intern))',
        re.IGNORECASE,
    ),
]


def extract_role(subject: str, body: str) -> str:
    text = f"{subject}\n{body[:600]}"
    for pat in _ROLE_PATTERNS:
        m = pat.search(text)
        if m:
            try:
                role = m.group(1).strip()
            except IndexError:
                role = m.group(0).strip()
            role = re.sub(r'\s+', ' ', role)
            if 2 < len(role) <= 80 and len(role.split()) <= 8:
                return role.title()
    return "Unknown"


# ---------------------------------------------------------------------------
# Main pipeline entry point
# ---------------------------------------------------------------------------

def classify_job_email(
    subject: str,
    sender: str,
    date: str,
    body_raw: str,
    *,
    company: str = "Unknown",
    role: str = "Unknown",
) -> dict:
    """
    Full pipeline: clean → deterministic → LLM (only if needed).

    Returns dict with:
        status, confidence, evidence_quote, reason,
        company, role, needs_human_review
    """
    clean = clean_body(body_raw)

    # 1 — Deterministic regex rules (instant, handles ~85% of emails)
    det = deterministic_classify(clean)
    if det is not None:
        det["company"] = company
        det["role"]    = role
        return det

    # 2 — HuggingFace bart-large-mnli zero-shot (for ambiguous cases)
    try:
        from hf_classifier import classify as hf_classify
        hf = hf_classify(subject, sender, clean)
        if hf and hf.get("confidence", 0) >= 0.55:
            hf["company"] = hf.get("company") or company
            hf["role"]    = hf.get("role")    or role
            return hf
    except Exception:
        pass

    # 3 — Groq LLM safety net (only if HF fails or is very uncertain)
    llm = llm_classify(subject, sender, date, clean)
    llm["company"] = llm.get("company") or company
    llm["role"]    = llm.get("role")    or role
    return llm


# ---------------------------------------------------------------------------
# Map new pipeline statuses → legacy sub_status (for frontend compatibility)
# ---------------------------------------------------------------------------

def status_to_sub_status(pipeline_result: dict, body_clean: str) -> tuple[str, bool]:
    """
    Returns (sub_status, action_required).
    Breaks WAITING into more specific sub-statuses based on body content.
    """
    status = pipeline_result.get("status", "NEEDS_REVIEW")

    if status == "REJECTED":
        return "Rejected", False

    if status == "OFFERED":
        return "Offer", True

    if status == "NOT_JOB_APPLICATION":
        return "Not Job", False

    if status == "NEEDS_REVIEW":
        return "Needs Review", False

    # WAITING — sub-categorise
    text = body_clean.lower()
    if any(p.search(text) for p, _ in _WAITING[:8]):          # schedule/interview patterns
        return "Interview", True
    if re.search(r'assessment|coding test|take.home|hackerrank|codility|codesignal', text, re.I):
        return "Assessment", True
    if re.search(r'background check|document|id proof|reference check', text, re.I):
        return "Action Required", True
    return "Waiting", False
