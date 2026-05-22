from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable

from joblib import dump, load
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer

CLASSIFICATION_LABELS = [
    "payment_completed",
    "payment_due",
    "deadline_upcoming",
    "important_unread",
    "waiting_for_reply",
    "immediate_action_required",
    "reply_needed",
    "positive_response",
    "job_related",
    "selected",
    "rejected",
    "in_progress",
    "social",
    "promotion",
    "spam",
    "personal",
    "document_required",
    "interview_scheduled",
    "assessment_required",
    "security_alert",
]

MODEL_DIR = Path(__file__).resolve().parent / "model_artifacts"
MODEL_PATH = MODEL_DIR / "email_classifier.joblib"
MLB_PATH = MODEL_DIR / "email_classifier_labels.joblib"
METRICS_PATH = MODEL_DIR / "email_classifier_metrics.json"
DATASET_PATH = Path(__file__).resolve().parent / "data" / "generated_training_dataset.jsonl"

PERSONAL_DOMAINS = {"gmail.com", "yahoo.com", "outlook.com", "hotmail.com", "icloud.com", "proton.me", "protonmail.com"}

PATTERNS: dict[str, tuple[str, ...]] = {
    "payment_completed": (
        "payment received", "payment successful", "receipt", "invoice paid",
        "payment confirmation", "charged successfully", "we received your payment",
    ),
    "payment_due": (
        "payment due", "amount due", "past due", "overdue", "pay now",
        "due date", "invoice #", "outstanding balance", "final notice",
    ),
    "deadline_upcoming": (
        "deadline", "by tomorrow", "within 24 hours", "expires today",
        "before end of day", "last date", "scheduled for", "tomorrow at",
    ),
    "waiting_for_reply": (
        "following up", "just checking in", "awaiting your response",
        "haven't heard back", "let us know", "kind reminder",
    ),
    "immediate_action_required": (
        "urgent", "immediate action required", "action required", "respond immediately",
        "verify now", "complete now", "submit today", "pay immediately",
    ),
    "reply_needed": (
        "please reply", "reply back", "respond to this email", "confirm your availability",
        "let me know if", "please confirm",
    ),
    "positive_response": (
        "great news", "happy to share", "congratulations", "we are pleased",
        "impressed with your profile", "excited to move forward",
    ),
    "job_related": (
        "application", "candidate", "recruiter", "role", "position",
        "hiring team", "interview", "job", "talent acquisition",
    ),
    "selected": (
        "shortlisted", "we are pleased to offer", "pleased to extend an offer",
        "offer letter", "offer of employment", "we would like to offer you",
        "advance to the next round", "welcome aboard", "excited to have you",
        "thrilled to have you", "happy to have you join", "you have been selected",
        "we have selected you", "we'd love to have you",
    ),
    "rejected": (
        # Direct rejection
        "regret to inform", "not selected", "position has been filled",
        "role has been filled", "application was unsuccessful",
        "application has been unsuccessful", "regret to let you know",
        "regret to say", "we regret",
        # "moving forward" family — the most common polite rejection phrasing
        "moving forward with other", "moving forward with another",
        "move forward with other", "move forward with another",
        "not moving forward", "will not be moving forward",
        "won't be moving forward", "not be moving forward",
        "unable to move forward", "cannot move forward",
        "decided to move forward with other", "chosen to move forward with other",
        "going to move forward with other",
        # "proceed" family
        "not proceeding with your", "not proceed with your",
        "will not be proceeding", "won't be proceeding",
        "not be proceeding", "cannot proceed with",
        # "pursue / go with" family
        "pursue other candidates", "pursuing other candidates",
        "pursue other applicants", "pursuing other applicants",
        "going with another candidate", "gone with another candidate",
        "chosen another candidate", "selected another candidate",
        "opted for another candidate", "decided to go with another",
        "we have selected another", "we've selected another",
        # "fit" phrases
        "not the right fit", "not a good fit", "not a fit for",
        "not a strong fit", "not an ideal fit", "not a match",
        "not what we are looking for", "does not meet our current",
        # "direction" phrases
        "different direction", "going in a different direction",
        "decided to go in another direction", "moving in a different direction",
        # "consideration" phrases
        "after careful consideration", "after careful review",
        "after thorough consideration", "after reviewing all",
        "after reviewing many", "after much consideration",
        # "unable / cannot offer" phrases
        "unable to offer you", "cannot offer you", "not able to offer",
        "not in a position to offer", "not be offering",
        # "at this time" rejections
        "at this time we will not", "at this time, we will not",
        "at this time we are unable", "at this time, we are unable",
        "at this time, we are not", "at this time we are not",
        "at this time, we cannot", "at this time we cannot",
        # High-volume / competitive boilerplate
        "high volume of applications", "large number of applications",
        "large number of applicants", "many qualified candidates",
        "highly competitive pool", "exceptional pool",
        "strong pool of candidates", "volume of applications",
        # Polite closings that signal rejection
        "wish you the best", "best of luck in your",
        "success in your job search", "success in your search",
        "all the best in your future endeavors",
        "all the best with your job search",
        # Misc hard signals
        "not shortlisted", "not been shortlisted",
        "candidacy will not", "no longer considering",
        "decided not to move forward", "have decided not to",
        "chosen not to move forward", "not be advancing",
        "not advancing your application", "unfortunately",
        "other candidates", "other applicants",
    ),
    "in_progress": (
        "under review", "in progress", "next steps", "currently reviewing",
        "application received", "we will get back to you",
    ),
    "social": (
        "liked your post", "commented on", "connection request", "mentioned you",
        "new follower", "tagged you",
    ),
    "promotion": (
        "discount", "limited time", "promo code", "shop now", "special offer",
        "sale ends", "deal of the day",
    ),
    "spam": (
        "claim your prize", "guaranteed income", "bitcoin opportunity",
        "winner", "act now", "lottery", "risk free",
    ),
    "personal": (
        "family", "dinner", "weekend", "catch up", "birthday", "friend",
        "bro", "hey man",
    ),
    "document_required": (
        "upload documents", "attach your documents", "send your resume",
        "submit passport", "provide id proof", "share bank details",
    ),
    "interview_scheduled": (
        "interview scheduled", "schedule an interview", "interview invitation",
        "phone screen", "zoom interview", "calendar invite",
    ),
    "assessment_required": (
        "coding assessment", "take-home assignment", "hackerrank", "codility",
        "complete assessment", "technical test",
    ),
    "security_alert": (
        "security alert", "new sign in", "suspicious activity", "verify your identity",
        "password reset", "two-factor", "login attempt",
    ),
}


def _clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "").strip())


def _extract_company(sender_email: str) -> str:
    domain = sender_email.split("@")[-1].lower().strip()
    if not domain:
        return "Unknown"
    stem = domain.split(".")[0]
    if stem in {"mail", "noreply", "notifications", "updates"}:
        return "Unknown"
    return stem.replace("-", " ").replace("_", " ").title()


def _extract_role(subject: str, body: str) -> str:
    text = f"{subject}\n{body[:600]}"
    patterns = [
        r"(?:role|position|application)\s+(?:for|of)\s+([A-Z][A-Za-z/&\-]{2,20}(?:\s+[A-Z][A-Za-z/&\-]{2,20}){0,4})",
        r"([A-Z][A-Za-z/&\-]{2,20}(?:\s+[A-Z][A-Za-z/&\-]{2,20}){0,4})\s+(?:role|position)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            role = _clean_text(match.group(1))
            if len(role.split()) <= 8:
                return role
    return "Unknown"


def _text_features(subject: str, body: str, sender: str) -> str:
    return _clean_text(
        f"subject: {subject}\nfrom: {sender}\nbody: {body[:2500]}"
    ).lower()


def _augment(labels: set[str], subject: str, body: str, sender: str, is_read: bool, user_replied: bool) -> set[str]:
    text = _text_features(subject, body, sender)
    sender_domain = sender.split("@")[-1].lower()

    for label, phrases in PATTERNS.items():
        if any(phrase in text for phrase in phrases):
            labels.add(label)

    # If rejection is detected, strip conflicting positive signals — rejection wins.
    if "rejected" in labels:
        labels.discard("selected")
        labels.discard("positive_response")

    if sender_domain in {"linkedin.com", "twitter.com", "facebookmail.com", "instagram.com", "github.com"}:
        labels.add("social")
    if sender_domain in {"paypal.com", "stripe.com", "bill.com", "quickbooks.com"}:
        if "payment" in text or "invoice" in text or "receipt" in text:
            labels.add("payment_due" if "due" in text or "overdue" in text else "payment_completed")
    if sender_domain in PERSONAL_DOMAINS and not (labels & {"promotion", "spam", "social", "payment_due", "payment_completed"}):
        labels.add("personal")
    if "unsubscribe" in text or "shop now" in text or "special offer" in text:
        labels.add("promotion")
    if "application" in text or "interview" in text or "recruit" in text or "hiring" in text or "candidate" in text or "position" in text or "role" in text:
        labels.add("job_related")
    if any(word in text for word in ("tomorrow", "today", "deadline", "expires", "scheduled")):
        labels.add("deadline_upcoming")
    if not is_read and labels & {"payment_due", "security_alert", "interview_scheduled", "assessment_required", "document_required", "reply_needed"}:
        labels.add("important_unread")
    if user_replied and labels & {"job_related", "personal"}:
        labels.add("waiting_for_reply")
    if labels & {"payment_due", "security_alert", "assessment_required", "document_required"}:
        labels.add("immediate_action_required")
    if labels & {"assessment_required", "document_required", "interview_scheduled", "selected", "rejected"}:
        labels.add("job_related")
    if labels & {"selected", "interview_scheduled"} and "rejected" not in labels:
        labels.add("positive_response")
    return labels


def _training_templates() -> dict[str, dict[str, Iterable[str]]]:
    return {
        "payment_completed": {
            "subjects": ["Payment received for invoice INV-2048", "Receipt for your monthly subscription", "Your card was charged successfully"],
            "senders": ["billing@stripe.com", "receipts@paypal.com", "accounts@quickbooks.com"],
            "bodies": ["We received your payment of $245.00. Receipt attached for your records.", "Your subscription renewal payment was processed successfully today.", "Thanks for your payment. The invoice is now marked as paid."],
        },
        "payment_due": {
            "subjects": ["Invoice INV-8832 is due tomorrow", "Final notice: payment due", "Outstanding balance on your account"],
            "senders": ["billing@bill.com", "payments@stripe.com", "finance@vendorhub.com"],
            "bodies": ["Your payment is due on Friday. Please pay now to avoid interruption.", "This invoice is overdue. Immediate payment is required.", "Amount due: $130.00. Click pay now to settle the balance."],
        },
        "deadline_upcoming": {
            "subjects": ["Deadline reminder for your submission", "Interview tomorrow at 10 AM", "Action required before end of day"],
            "senders": ["updates@portal.com", "recruiting@futuretech.com", "support@service.com"],
            "bodies": ["The deadline is tomorrow and expires at 5 PM.", "Your session is scheduled for tomorrow morning. Please be ready.", "Please complete the requested steps before end of day."],
        },
        "important_unread": {
            "subjects": ["Urgent follow-up needed today", "Unread reminder: verify your account", "Please review this immediately"],
            "senders": ["alerts@securebank.com", "noreply@service.com", "support@portal.com"],
            "bodies": ["This is a high priority message that needs your attention today.", "We still need your response and the message remains unread.", "Your account access may be affected if you do not review this email."],
        },
        "waiting_for_reply": {
            "subjects": ["Following up on my previous email", "Awaiting your response", "Just checking in"],
            "senders": ["recruiter@company.com", "friend@gmail.com", "manager@startup.io"],
            "bodies": ["I wanted to follow up because I haven't heard back yet.", "We're awaiting your response before we can proceed.", "Just checking in to see if you had any updates for us."],
        },
        "immediate_action_required": {
            "subjects": ["Immediate action required on your account", "Urgent: complete your task now", "Respond immediately to avoid delay"],
            "senders": ["security@securebank.com", "recruiting@futuretech.com", "support@vendorhub.com"],
            "bodies": ["Immediate action required. Verify now to keep access.", "Please complete the required action right now.", "Urgent request: submit the missing item today."],
        },
        "reply_needed": {
            "subjects": ["Please confirm your availability", "Can you reply by today?", "Respond to this email to continue"],
            "senders": ["recruiter@company.com", "teamlead@startup.io", "friend@yahoo.com"],
            "bodies": ["Please reply with your availability for the next step.", "Respond to this email so we can lock in the schedule.", "Let me know if this works for you."],
        },
        "positive_response": {
            "subjects": ["Great news about your application", "Congratulations from our team", "Happy to move forward"],
            "senders": ["talent@brightlabs.ai", "recruiting@futuretech.com", "manager@startup.io"],
            "bodies": ["Congratulations, we are happy to move you forward.", "Great news. The team was impressed with your profile.", "We are pleased with your interview and would like to continue."],
        },
        "job_related": {
            "subjects": ["Update on your application", "Regarding the software engineer role", "Next steps in our hiring process"],
            "senders": ["recruiter@company.com", "careers@futuretech.com", "jobs@startup.io"],
            "bodies": ["Your application for the backend engineer position is under review.", "The hiring team is reviewing candidates for this role.", "We wanted to share an update on the position you applied for."],
        },
        "selected": {
            "subjects": [
                "Offer for the product engineer role",
                "Shortlisted for the next stage",
                "We would like to offer you a position",
                "Congratulations! You have been selected",
                "Offer letter enclosed",
            ],
            "senders": ["recruiting@futuretech.com", "talent@brightlabs.ai", "careers@startup.io"],
            "bodies": [
                "We are pleased to offer you the position of Software Engineer. Please find the offer letter attached.",
                "Congratulations! You have been shortlisted for the final round. We are excited to have you move forward.",
                "We would like to extend an offer of employment. Please review the attached offer letter.",
                "Great news — you have been selected for the role! Welcome aboard, we are thrilled to have you join the team.",
                "We are delighted to offer you the Software Engineer position. The offer letter is attached for your review.",
                "After reviewing all candidates, you have been selected to move forward to the next round.",
            ],
        },
        "rejected": {
            "subjects": [
                "Update on your application status",
                "We will not be moving forward",
                "Position has been filled",
                "Your application for the Software Engineer role",
                "Thank you for your interest",
                "Application status update",
                "Regarding your application",
                "Update regarding your candidacy",
            ],
            "senders": ["recruiting@futuretech.com", "jobs@company.com", "careers@startup.io",
                        "noreply@greenhouse.io", "talent@brightlabs.ai", "hr@bigcorp.com"],
            "bodies": [
                "We regret to inform you that we are moving forward with other candidates.",
                "Unfortunately, you were not selected for this role.",
                "The position has been filled and we will not proceed.",
                "After careful consideration, we have decided to move forward with other applicants whose experience more closely aligns with our current needs.",
                "Due to the high volume of applications we received, we will not be moving forward with your candidacy at this time.",
                "We have reviewed your application and, after careful review, we will not be proceeding with your application.",
                "Thank you for taking the time to interview with us. After much deliberation, we have decided to go with another candidate.",
                "We appreciate your interest in the role, but we are not moving forward with your application.",
                "We had a very competitive pool of candidates and, unfortunately, we will not be advancing your application.",
                "After thoughtful consideration, we have chosen to move forward with other candidates whose background more closely matches our requirements.",
                "We will not be moving forward with your candidacy for this position. We wish you the best in your job search.",
                "We appreciated the opportunity to learn about your background. Unfortunately, we have decided to pursue other candidates at this time.",
                "Thank you for your patience. After reviewing many strong applications, we are unable to offer you a position.",
                "We received a high volume of applications for this role. After careful review, we are going in a different direction.",
                "We have filled this position and will not be moving forward with your application.",
                "We went with another candidate who was a closer fit for the role. We wish you all the best.",
                "At this time, we are not able to move forward with your application. Thank you for your interest.",
                "After reviewing your profile, we feel it is not the right fit for our team at this stage.",
                "We appreciate your time but will not be proceeding further with your application.",
                "Unfortunately, the role has been filled by another candidate. We encourage you to apply again in the future.",
            ],
        },
        "in_progress": {
            "subjects": ["Your application is under review", "We are still reviewing your profile", "Process update: in progress"],
            "senders": ["jobs@company.com", "recruiter@startup.io", "talent@futuretech.com"],
            "bodies": ["Your application is currently under review.", "The hiring process is still in progress and we will share next steps.", "We received your application and will get back to you soon."],
        },
        "social": {
            "subjects": ["Someone liked your post", "New connection request", "You were mentioned in a comment"],
            "senders": ["notifications@linkedin.com", "noreply@github.com", "update@facebookmail.com"],
            "bodies": ["A new connection request is waiting for you.", "Someone mentioned you in a discussion thread.", "Your post received a new reaction today."],
        },
        "promotion": {
            "subjects": ["50% off for the weekend", "Limited-time promo code inside", "Shop now and save big"],
            "senders": ["offers@shopnow.com", "deals@store.com", "sales@brand.co"],
            "bodies": ["Use this promo code for a limited time discount.", "Huge sale ends tonight. Shop now.", "Special offer for subscribers with free shipping."],
        },
        "spam": {
            "subjects": ["Claim your prize now", "Guaranteed income from home", "You are our lucky winner"],
            "senders": ["winner@fastmoney.biz", "promo@wealthpilot.co", "offers@freecash.win"],
            "bodies": ["Act now to claim your guaranteed reward.", "This risk free investment will make you rich fast.", "You won the lottery. Reply now with your details."],
        },
        "personal": {
            "subjects": ["Dinner this weekend?", "Hey man long time", "Family trip update"],
            "senders": ["friend@gmail.com", "mom@yahoo.com", "brother@outlook.com"],
            "bodies": ["Want to catch up this weekend for dinner?", "Hey man, just checking in on you.", "Family trip plans are coming together."],
        },
        "document_required": {
            "subjects": ["Please upload your documents", "Documents required for onboarding", "Need your ID proof today"],
            "senders": ["hr@futuretech.com", "onboarding@startup.io", "recruiting@brightlabs.ai"],
            "bodies": ["Please upload your documents including passport and ID proof.", "Send your resume and address proof today.", "We need your bank details and signed documents to continue."],
        },
        "interview_scheduled": {
            "subjects": ["Interview scheduled for Tuesday", "Invitation to a Zoom interview", "Phone screen confirmation"],
            "senders": ["recruiting@futuretech.com", "talent@startup.io", "jobs@brightlabs.ai"],
            "bodies": ["Your interview is scheduled for Tuesday at 2 PM.", "We would like to invite you to a Zoom interview.", "This email confirms your phone screen slot."],
        },
        "assessment_required": {
            "subjects": ["Complete your coding assessment", "Take-home assignment inside", "Hackerrank link for your application"],
            "senders": ["recruiting@futuretech.com", "assessments@startup.io", "jobs@brightlabs.ai"],
            "bodies": ["Please complete the coding assessment within 48 hours.", "Your take-home assignment is attached.", "Use the Hackerrank link below to finish the test."],
        },
        "security_alert": {
            "subjects": ["Security alert for your account", "New sign-in detected", "Verify your identity now"],
            "senders": ["security@bank.com", "alerts@service.com", "noreply@accounts.com"],
            "bodies": ["We detected a new sign-in from a new device.", "Suspicious activity was noticed on your account.", "Verify your identity now to secure access."],
        },
    }


def build_training_samples() -> list[dict]:
    samples: list[dict] = []
    templates = _training_templates()

    for primary_label, config in templates.items():
        for subject in config["subjects"]:
            for sender in config["senders"]:
                for body in config["bodies"]:
                    labels = _augment({primary_label}, subject, body, sender, is_read=False, user_replied=False)
                    samples.append({
                        "subject": subject,
                        "sender": sender,
                        "body": body,
                        "labels": sorted(labels),
                    })

    hard_negatives = [
        ("Order confirmation from Amazon", "orders@amazon.com", "Your order has shipped and will arrive tomorrow.", {"promotion"}),
        ("Reminder to pay rent", "landlord@gmail.com", "Please send the rent by tomorrow morning.", {"payment_due", "personal", "deadline_upcoming"}),
        ("LinkedIn job alert", "notifications@linkedin.com", "New jobs for software engineer near Dallas.", {"social", "promotion", "job_related"}),
        ("Password reset code", "noreply@service.com", "Use this code to reset your password securely.", {"security_alert", "immediate_action_required"}),
        ("Catch up soon", "friend@gmail.com", "Reply when free, let's grab coffee this week.", {"personal", "reply_needed"}),
    ]
    for subject, sender, body, labels in hard_negatives:
        samples.append({
            "subject": subject,
            "sender": sender,
            "body": body,
            "labels": sorted(_augment(set(labels), subject, body, sender, is_read=False, user_replied=False)),
        })

    return samples


class LocalEmailClassifier:
    def __init__(self) -> None:
        self.pipeline: Pipeline | None = None
        self.mlb: MultiLabelBinarizer | None = None
        self.metrics: dict[str, float] = {}

    def load(self) -> bool:
        if MODEL_PATH.exists() and MLB_PATH.exists():
            self.pipeline = load(MODEL_PATH)
            self.mlb = load(MLB_PATH)
            if METRICS_PATH.exists():
                try:
                    self.metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
                except Exception:
                    self.metrics = {}
            return True
        return False

    def train(self) -> None:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)

        samples = build_training_samples()
        DATASET_PATH.write_text(
            "\n".join(json.dumps(sample, ensure_ascii=True) for sample in samples),
            encoding="utf-8",
        )

        texts = [_text_features(sample["subject"], sample["body"], sample["sender"]) for sample in samples]
        label_sets = [sample["labels"] for sample in samples]

        self.mlb = MultiLabelBinarizer(classes=CLASSIFICATION_LABELS)
        y = self.mlb.fit_transform(label_sets)
        x_train, x_test, y_train, y_test = train_test_split(texts, y, test_size=0.2, random_state=42)

        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
            ("clf", OneVsRestClassifier(LogisticRegression(max_iter=2500, class_weight="balanced", solver="liblinear", C=4.0))),
        ])
        self.pipeline.fit(x_train, y_train)

        pred = self.pipeline.predict(x_test)
        self.metrics = {
            "samples": float(len(samples)),
            "micro_f1": round(float(f1_score(y_test, pred, average="micro", zero_division=0)), 4),
            "macro_f1": round(float(f1_score(y_test, pred, average="macro", zero_division=0)), 4),
        }

        dump(self.pipeline, MODEL_PATH)
        dump(self.mlb, MLB_PATH)
        METRICS_PATH.write_text(json.dumps(self.metrics, indent=2), encoding="utf-8")

    def predict(self, subject: str, body: str, sender: str, is_read: bool, user_replied: bool) -> tuple[list[str], dict[str, float]]:
        if self.pipeline is None or self.mlb is None:
            if not self.load():
                self.train()

        assert self.pipeline is not None
        assert self.mlb is not None

        text = _text_features(subject, body, sender)
        raw_probs = self.pipeline.predict_proba([text])[0]
        scores = {label: round(float(score), 4) for label, score in zip(self.mlb.classes_, raw_probs)}

        selected = {label for label, score in scores.items() if score >= 0.42}
        if not selected:
            selected = {max(scores, key=scores.get)}

        boosted = _augment(selected, subject, body, sender, is_read=is_read, user_replied=user_replied)
        ranked = sorted(boosted, key=lambda label: scores.get(label, 0.0), reverse=True)
        return ranked, scores


@lru_cache(maxsize=1)
def get_email_classifier() -> LocalEmailClassifier:
    clf = LocalEmailClassifier()
    clf.load()
    return clf


def _legacy_status_from_labels(labels: list[str]) -> tuple[str, str]:
    label_set = set(labels)

    if "payment_due" in label_set:
        return "payment", "Near Due" if "deadline_upcoming" in label_set or "immediate_action_required" in label_set else "Due"
    if "payment_completed" in label_set:
        return "payment", "Paid"
    if "job_related" in label_set:
        if "rejected" in label_set:
            return "job", "Rejected"
        if "interview_scheduled" in label_set:
            return "job", "Interview"
        if {"assessment_required", "document_required", "reply_needed", "immediate_action_required"} & label_set:
            return "job", "Action Required"
        if "selected" in label_set:
            return "job", "Offer"
        return "job", "Waiting" if {"in_progress", "waiting_for_reply"} & label_set else "Waiting"
    if "social" in label_set:
        return "social", "General"
    if "promotion" in label_set:
        return "newsletter", "General"
    return "other", "General"


def _action_type_from_labels(labels: list[str]) -> str | None:
    label_set = set(labels)
    if "security_alert" in label_set:
        return "Verify account security"
    if "interview_scheduled" in label_set:
        return "Prepare for interview"
    if "payment_due" in label_set:
        return "Pay pending invoice"
    if "assessment_required" in label_set:
        return "Complete assessment"
    if "document_required" in label_set:
        return "Submit documents"
    if "reply_needed" in label_set:
        return "Reply to sender"
    return None


def _pick_primary_label(labels: list[str], scores: dict[str, float]) -> str:
    priority = [
        "security_alert",
        "payment_due",
        "payment_completed",
        "rejected",          # rejection beats everything else job-related
        "interview_scheduled",
        "assessment_required",
        "document_required",
        "reply_needed",
        "selected",
        "positive_response",
        "job_related",
        "social",
        "promotion",
        "spam",
        "personal",
        "deadline_upcoming",
        "important_unread",
        "waiting_for_reply",
        "immediate_action_required",
        "in_progress",
    ]
    available = set(labels)
    for label in priority:
        if label in available:
            return label
    return max(scores, key=scores.get)


def classify_email(
    subject: str,
    body: str,
    sender: str,
    *,
    is_read: bool = True,
    user_replied: bool = False,
) -> dict:
    classifier = get_email_classifier()
    predicted_labels, scores = classifier.predict(subject, body, sender, is_read=is_read, user_replied=user_replied)

    category, sub_status = _legacy_status_from_labels(predicted_labels)
    company = _extract_company(sender)
    role = _extract_role(subject, body)
    primary_label = _pick_primary_label(predicted_labels, scores) if predicted_labels else "in_progress"
    action_required = bool({"payment_due", "immediate_action_required", "reply_needed", "document_required", "assessment_required", "security_alert"} & set(predicted_labels))

    return {
        "category": category,
        "sub_status": sub_status,
        "company": company,
        "role": role,
        "action_required": action_required,
        "action_type": _action_type_from_labels(predicted_labels),
        "primary_label": primary_label,
        "predicted_labels": predicted_labels,
        "classification_scores": scores,
        "model_metrics": classifier.metrics,
    }
