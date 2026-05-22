import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

llm = ChatGroq(
    model="llama3-70b-8192",
    temperature=0.7,
    max_tokens=600,
    api_key=os.getenv("GROQ_API_KEY"),
)

# Context hint per (category, sub_status) combination
DRAFT_CONTEXTS = {
    "job:Interview":        "Write a warm, professional reply confirming excitement about the interview and asking to confirm the time/format if not already stated.",
    "job:Offer":            "Write a professional reply acknowledging the job offer with genuine enthusiasm. Express gratitude and say you will review the offer details carefully.",
    "job:Rejected":         "Write a gracious, brief reply to a job rejection. Thank them for their time, wish them well, and express genuine interest in future opportunities.",
    "job:Action Required":  "Write a professional reply acknowledging the task (assessment / form / document) and confirming you will complete it promptly.",
    "job:Waiting":          "Write a short, polite follow-up asking for a status update on your application. Keep it brief — one or two sentences.",
    "payment:Due":          "Write a professional email either confirming you will process the payment or requesting clarification on the invoice details.",
    "payment:Near Due":     "Write an urgent but professional email acknowledging the overdue notice and confirming immediate action.",
    "payment:Paid":         "Write a short acknowledgment confirming receipt of the payment confirmation.",
    "newsletter:Job Alert": "Write a quick note to the sender asking to be connected with the hiring team for a specific role mentioned.",
    "other:General":        "Write a concise, professional reply to this email.",
}

DRAFT_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a professional email writer. Write a concise, natural follow-up email draft.
Return ONLY valid JSON — no markdown, no extra text.

Rules:
- 3 to 6 sentences maximum — keep it tight
- Sound like a real human, not a template
- Address the sender by first name if known
- Do NOT invent specific facts (salary, dates, names) you weren't given
- End with "Best regards," on its own line, followed by a blank name placeholder "[Your Name]"
- Tone should match the context (enthusiastic for offers, gracious for rejections, professional for payments)
""",
    ),
    (
        "human",
        """Original email details:
Subject: {subject}
From: {sender_name} <{sender_email}>
Category: {category} — {sub_status}
Body excerpt: {body_snippet}

Your task: {draft_context}

Return JSON:
{{
  "subject": "Re: {subject_raw}",
  "body": "full draft body with greeting, content, and sign-off"
}}""",
    ),
])

draft_chain = DRAFT_PROMPT | llm | JsonOutputParser()


def generate_followup_draft(email_detail, user_email: str) -> dict:
    """Generate a context-aware follow-up draft for the given email."""
    key = f"{email_detail.category}:{email_detail.sub_status}"
    context = DRAFT_CONTEXTS.get(key, DRAFT_CONTEXTS["other:General"])

    sender_first = (email_detail.sender or "").split()[0] if email_detail.sender else "there"
    body_snippet = (getattr(email_detail, "body_text", None) or email_detail.snippet or "")[:700]

    try:
        result = draft_chain.invoke({
            "subject": email_detail.subject,
            "subject_raw": email_detail.subject,
            "sender_name": email_detail.sender or "Hiring Team",
            "sender_email": email_detail.sender_email,
            "category": email_detail.category,
            "sub_status": email_detail.sub_status,
            "body_snippet": body_snippet,
            "draft_context": context,
        })

        return {
            "to": email_detail.sender_email,
            "subject": result.get("subject", f"Re: {email_detail.subject}"),
            "body": result.get("body", _fallback_body(sender_first, email_detail.subject)),
        }
    except Exception:
        return {
            "to": email_detail.sender_email,
            "subject": f"Re: {email_detail.subject}",
            "body": _fallback_body(sender_first, email_detail.subject),
        }


def _fallback_body(sender_first: str, subject: str) -> str:
    return (
        f"Dear {sender_first},\n\n"
        f"Thank you for your email regarding \"{subject}\". "
        f"I wanted to follow up and let you know I've received your message.\n\n"
        f"Best regards,\n[Your Name]"
    )
