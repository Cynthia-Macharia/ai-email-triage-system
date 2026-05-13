import os
import base64
import json
import time
import asyncio
import logging
import anthropic
import gspread
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from functools import wraps
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

# ─── 1. STRUCTURED LOGGING ────────────────────────────────────────────────────
class JSONFormatter(logging.Formatter):
    """Outputs logs as JSON — readable by Cloud Logging, Datadog, ELK etc."""
    def format(self, record):
        log_entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
        }
        if hasattr(record, "extra"):
            log_entry.update(record.extra)
        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_entry)

def setup_logger():
    logger = logging.getLogger("email_triage")
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(JSONFormatter())
    logger.addHandler(handler)
    # Also write to file for local debugging
    file_handler = logging.FileHandler("triage.log")
    file_handler.setFormatter(JSONFormatter())
    logger.addHandler(file_handler)
    return logger

logger = setup_logger()


# ─── 2. CONFIG ────────────────────────────────────────────────────────────────
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
SLACK_WEBHOOK_URL = os.environ.get("SLACK_WEBHOOK_URL")
ONCALL_NAME       = os.environ.get("ONCALL_ENGINEER_NAME", "On-Call Engineer")
ONCALL_EMAIL      = os.environ.get("ONCALL_ENGINEER_EMAIL", "oncall@company.com")
SPREADSHEET_NAME  = "Email Triage Log"
EMAILS_TO_FETCH   = 10
MAX_WORKERS       = 4        # Concurrent email processing threads
MAX_RETRIES       = 3        # Retry attempts per API call
RETRY_BASE_DELAY  = 1.0      # Base delay in seconds for exponential backoff

HAIKU_MODEL  = "claude-haiku-4-5-20251001"
SONNET_MODEL = "claude-sonnet-4-6"

SCOPES = [
    "https://www.googleapis.com/auth/gmail.modify",
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive"
]

P1_KEYWORDS = [
    "production", "outage", "down", "enterprise client",
    "authentication", "critical", "impacting", "eu region",
    "failed", "escalated", "cannot access", "affecting customers"
]

# ─── OBSERVABILITY: track metrics ─────────────────────────────────────────────
metrics = {
    "total_processed": 0,
    "total_errors": 0,
    "total_retries": 0,
    "p1_count": 0,
    "p2_count": 0,
    "api_calls": 0,
    "start_time": None,
    "latencies": []
}


# ─── 3. RETRY WITH EXPONENTIAL BACKOFF ────────────────────────────────────────
def with_retry(max_retries=MAX_RETRIES, base_delay=RETRY_BASE_DELAY):
    """
    Decorator that retries any function on failure with exponential backoff.
    Usage: @with_retry() above any function that calls an external API.
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    wait_time = base_delay * (2 ** attempt)  # 1s, 2s, 4s
                    metrics["total_retries"] += 1
                    logger.warning(
                        f"Attempt {attempt + 1}/{max_retries} failed for {func.__name__}",
                        extra={
                            "function": func.__name__,
                            "attempt": attempt + 1,
                            "wait_seconds": wait_time,
                            "error": str(e)
                        }
                    )
                    if attempt < max_retries - 1:
                        time.sleep(wait_time)
            logger.error(
                f"All {max_retries} attempts failed for {func.__name__}",
                extra={"function": func.__name__, "final_error": str(last_exception)}
            )
            raise last_exception
        return wrapper
    return decorator


# ─── 4. SEVERITY SCORING ──────────────────────────────────────────────────────
def score_severity(subject: str, body: str, category: str) -> str:
    if category == "IGNORE":
        return "P4"
    combined = (subject + " " + body).lower()
    p1_matches = sum(1 for kw in P1_KEYWORDS if kw in combined)
    if category == "URGENT" and p1_matches >= 2:
        return "P1"
    elif category == "URGENT":
        return "P2"
    elif category == "FOLLOW_UP":
        return "P3"
    return "P4"


# ─── 5. HARDENED AI TRIAGE ────────────────────────────────────────────────────
client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

@with_retry()
def classify_email(subject: str, body: str, sender: str) -> dict:
    """
    Step 1: Classify only — use Haiku, constrain output to JSON.
    TOKEN SAVING: JSON schema forces minimal output, max_tokens=60
    PROMPT HARDENING: strict schema prevents over-generation
    """
    prompt = f"""Classify this email. Return ONLY valid JSON. No explanation. No markdown.

{{"category": "URGENT|FOLLOW_UP|FYI|IGNORE", "reason": "max 10 words"}}

FROM: {sender[:80]}
SUBJECT: {subject[:120]}
BODY: {body[:250]}"""

    start = time.time()
    response = client.messages.create(
        model=HAIKU_MODEL,
        max_tokens=60,
        messages=[{"role": "user", "content": prompt}]
    )
    latency = round(time.time() - start, 3)
    metrics["api_calls"] += 1
    metrics["latencies"].append(latency)

    raw = response.content[0].text.strip()

    # Clean any markdown fences if Claude adds them
    raw = raw.replace("```json", "").replace("```", "").strip()

    try:
        result = json.loads(raw)
        category = result.get("category", "FYI").strip()
        reason   = result.get("reason", "No reason provided").strip()
    except json.JSONDecodeError:
        # Fallback parser if JSON fails
        logger.warning("JSON parse failed — using fallback parser", extra={"raw": raw})
        category, reason = "FYI", "Classification parsing failed"
        for line in raw.split("\n"):
            if "URGENT" in line:   category = "URGENT"
            elif "FOLLOW_UP" in line: category = "FOLLOW_UP"
            elif "IGNORE" in line:    category = "IGNORE"

    logger.info("Email classified", extra={
        "subject": subject[:50],
        "category": category,
        "latency_seconds": latency
    })
    return {"category": category, "reason": reason}


@with_retry()
def generate_reply(subject: str, body: str, sender: str, category: str) -> str:
    """
    Step 2: Generate reply — Sonnet for URGENT, Haiku for rest.
    TOKEN SAVING: max_tokens=120, tight prompt with no room for padding
    PROMPT HARDENING: explicit prohibitions on formatting
    """
    if category == "IGNORE":
        return "N/A"

    model = SONNET_MODEL if category == "URGENT" else HAIKU_MODEL
    sender_name = sender.split('<')[0].strip().split()[0] if sender else "there"

    prompt = f"""Write a professional email reply body only.
RULES: No subject line. No headers. No markdown. No asterisks. No "Here is a reply" preamble.
Start with: Dear {sender_name},
Maximum 3 sentences after the salutation.
Tone: {"decisive and urgent — confirm immediate escalation and timeline" if category == "URGENT" else "professional and helpful"}
Context: {subject[:100]}"""

    start = time.time()
    response = client.messages.create(
        model=model,
        max_tokens=120,
        messages=[{"role": "user", "content": prompt}]
    )
    latency = round(time.time() - start, 3)
    metrics["api_calls"] += 1
    metrics["latencies"].append(latency)

    logger.info("Reply generated", extra={
        "model": model,
        "category": category,
        "latency_seconds": latency
    })
    return response.content[0].text.strip()


def triage_email(subject: str, body: str, sender: str) -> dict:
    """
    Orchestrates classify + reply with full error handling.
    Each step fails independently — one failure doesn't kill the whole email.
    """
    result = {
        "category": "FYI",
        "reason": "Default — classification unavailable",
        "draft_reply": "N/A",
        "error": None
    }

    try:
        classification = classify_email(subject, body, sender)
        result["category"] = classification["category"]
        result["reason"]   = classification["reason"]
    except Exception as e:
        result["error"] = f"Classification failed: {str(e)}"
        metrics["total_errors"] += 1
        logger.error("Classification failed", extra={"subject": subject[:50], "error": str(e)})
        return result  # Return with defaults — don't crash

    try:
        result["draft_reply"] = generate_reply(subject, body, sender, result["category"])
    except Exception as e:
        result["draft_reply"] = "Reply generation unavailable — please respond manually."
        result["error"] = f"Reply generation failed: {str(e)}"
        metrics["total_errors"] += 1
        logger.error("Reply generation failed", extra={"error": str(e)})

    return result


# ─── 6. GMAIL ─────────────────────────────────────────────────────────────────
def get_gmail_service():
    creds = None
    if os.path.exists("token.json"):
        creds = Credentials.from_authorized_user_file("token.json", SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file("credentials.json", SCOPES)
            creds = flow.run_local_server(port=0)
        with open("token.json", "w") as token:
            token.write(creds.to_json())
    return build("gmail", "v1", credentials=creds)


def extract_body(payload):
    try:
        if "parts" in payload:
            for part in payload["parts"]:
                if part["mimeType"] == "text/plain":
                    data = part["body"].get("data", "")
                    return base64.urlsafe_b64decode(data).decode("utf-8", errors="ignore")
        elif "body" in payload:
            data = payload["body"].get("data", "")
            if data:
                return base64.urlsafe_b64decode(data).decode("utf-8", errors="ignore")
    except Exception as e:
        logger.warning("Body extraction failed", extra={"error": str(e)})
    return "No body content"


@with_retry()
def fetch_unread_emails(service, max_results=EMAILS_TO_FETCH):
    results = service.users().messages().list(
        userId="me", labelIds=["INBOX", "UNREAD"], maxResults=max_results
    ).execute()
    messages = results.get("messages", [])
    emails = []
    for msg in messages:
        try:
            msg_data = service.users().messages().get(
                userId="me", id=msg["id"], format="full"
            ).execute()
            headers = msg_data["payload"]["headers"]
            emails.append({
                "id":      msg["id"],
                "subject": next((h["value"] for h in headers if h["name"] == "Subject"), "No Subject"),
                "sender":  next((h["value"] for h in headers if h["name"] == "From"), "Unknown"),
                "date":    next((h["value"] for h in headers if h["name"] == "Date"), "Unknown"),
                "body":    extract_body(msg_data["payload"])[:500]
            })
        except Exception as e:
            logger.error("Failed to fetch email", extra={"msg_id": msg["id"], "error": str(e)})
            metrics["total_errors"] += 1
    return emails


# ─── 7. SLACK ─────────────────────────────────────────────────────────────────
@with_retry(max_retries=2)
def send_slack_alert(email: dict, result: dict, severity: str):
    if not SLACK_WEBHOOK_URL:
        logger.warning("Slack webhook not configured")
        return False

    if severity not in ["P1", "P2"]:
        return False

    color = {"P1": "#E05A2B", "P2": "#F5A623"}[severity]
    emoji = {"P1": "🚨", "P2": "⚠️"}[severity]

    message = {
        "text": f"{emoji} *{severity} Alert* — {email['subject'][:60]}",
        "attachments": [{
            "color": color,
            "blocks": [
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": (
                            f"*{emoji} {severity} — {'Production Incident' if severity == 'P1' else 'Warning'}*\n"
                            f"*From:* {email['sender'][:60]}\n"
                            f"*Subject:* {email['subject'][:80]}\n"
                            f"*Assessment:* {result['reason']}"
                        )
                    }
                },
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": f"*Suggested Response:*\n{result['draft_reply'][:300]}"
                    }
                },
                {
                    "type": "context",
                    "elements": [{
                        "type": "mrkdwn",
                        "text": f"👤 On-call: {ONCALL_NAME} | 🕐 {datetime.utcnow().strftime('%H:%M UTC')}"
                    }]
                }
            ]
        }]
    }

    data = json.dumps(message).encode("utf-8")
    req  = urllib.request.Request(
        SLACK_WEBHOOK_URL,
        data=data,
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        success = resp.status == 200
        logger.info("Slack alert sent", extra={"severity": severity, "status": resp.status})
        return success


# ─── 8. AUTO-REPLY ────────────────────────────────────────────────────────────
@with_retry(max_retries=2)
def send_auto_reply(service, email: dict, result: dict, severity: str):
    if severity not in ["P1", "P2"]:
        return False

    incident_ref = f"INC-{datetime.now().strftime('%Y%m%d%H%M%S')}"

    reply_body = (
        f"{result['draft_reply']}\n\n"
        f"Incident Reference: {incident_ref}\n"
        f"Assigned To: {ONCALL_NAME}\n"
        f"Priority: {severity}\n\n"
        f"Best regards,\n"
        f"riveAI Support Team"
    )

    raw_message = (
        f"To: {email['sender']}\r\n"
        f"Subject: Re: {email['subject']}\r\n"
        f"Content-Type: text/plain; charset=utf-8\r\n\r\n"
        f"{reply_body}"
    )

    encoded = base64.urlsafe_b64encode(raw_message.encode("utf-8")).decode("utf-8")
    service.users().messages().send(userId="me", body={"raw": encoded}).execute()
    logger.info("Auto-reply sent", extra={"to": email["sender"][:50], "ref": incident_ref})
    return True


# ─── 9. GOOGLE SHEETS ─────────────────────────────────────────────────────────
@with_retry()
def get_or_create_sheet():
    gc = gspread.oauth(
        credentials_filename="credentials.json",
        authorized_user_filename="token.json"
    )
    try:
        sheet = gc.open(SPREADSHEET_NAME).sheet1
    except gspread.SpreadsheetNotFound:
        sheet = gc.create(SPREADSHEET_NAME).sheet1
        sheet.append_row([
            "Timestamp", "Sender", "Subject", "Category",
            "Severity", "Reason", "Draft Reply", "Actions", "Error", "Latency(s)"
        ])
    return sheet


@with_retry()
def log_to_sheet(sheet, email: dict, result: dict, severity: str, actions: list):
    avg_latency = round(sum(metrics["latencies"][-2:]) / max(len(metrics["latencies"][-2:]), 1), 3)
    sheet.append_row([
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        email["sender"][:80],
        email["subject"][:100],
        result["category"],
        severity,
        result["reason"][:200],
        result["draft_reply"][:300],
        ", ".join(actions),
        result.get("error", ""),
        avg_latency
    ])


# ─── 10. CONCURRENT PROCESSING ────────────────────────────────────────────────
def process_single_email(args):
    """
    Processes one email completely — designed to run in a thread pool.
    Returns result dict for the main thread to handle notifications.
    """
    email, gmail_service, sheet = args

    try:
        result   = triage_email(email["subject"], email["body"], email["sender"])
        severity = score_severity(email["subject"], email["body"], result["category"])
        actions  = []

        if severity == "P1":
            metrics["p1_count"] += 1
            try:
                send_slack_alert(email, result, severity)
                actions.append("Slack P1 alert")
            except Exception as e:
                logger.error("Slack P1 failed", extra={"error": str(e)})

            try:
                send_auto_reply(gmail_service, email, result, severity)
                actions.append("Auto-reply sent")
            except Exception as e:
                logger.error("Auto-reply failed", extra={"error": str(e)})

            actions.append("On-call notified")

        elif severity == "P2":
            metrics["p2_count"] += 1
            try:
                send_slack_alert(email, result, severity)
                actions.append("Slack P2 alert")
            except Exception as e:
                logger.error("Slack P2 failed", extra={"error": str(e)})

        else:
            actions = ["Logged to Sheets"]

        try:
            log_to_sheet(sheet, email, result, severity, actions)
        except Exception as e:
            logger.error("Sheets logging failed", extra={"error": str(e)})

        metrics["total_processed"] += 1
        return {"email": email, "result": result, "severity": severity, "actions": actions}

    except Exception as e:
        metrics["total_errors"] += 1
        logger.error("Email processing failed completely", extra={
            "subject": email.get("subject", "unknown")[:50],
            "error": str(e)
        })
        return {"email": email, "result": {"category": "ERROR"}, "severity": "UNKNOWN", "actions": ["Failed"]}


# ─── 11. MAIN ─────────────────────────────────────────────────────────────────
def main():
    metrics["start_time"] = time.time()

    logger.info("Email triage system starting", extra={"version": "2.0", "max_workers": MAX_WORKERS})
    print("🚀 AI Email Triage — Enterprise v2.0")
    print("=" * 52)

    # Connect services with error handling
    try:
        gmail_service = get_gmail_service()
        logger.info("Gmail connected")
        print("✓ Gmail connected")
    except Exception as e:
        logger.error("Gmail connection failed", extra={"error": str(e)})
        print(f"❌ Gmail connection failed: {e}")
        return

    try:
        sheet = get_or_create_sheet()
        logger.info("Google Sheets connected")
        print("✓ Google Sheets connected")
    except Exception as e:
        logger.error("Sheets connection failed", extra={"error": str(e)})
        print(f"⚠️  Sheets unavailable — continuing without logging: {e}")
        sheet = None

    # Fetch emails
    try:
        emails = fetch_unread_emails(gmail_service)
        print(f"✓ Found {len(emails)} unread emails\n")
    except Exception as e:
        logger.error("Email fetch failed", extra={"error": str(e)})
        print(f"❌ Could not fetch emails: {e}")
        return

    if not emails:
        print("✓ Inbox clear.")
        return

    # Process concurrently
    print(f"🤖 Processing {len(emails)} emails with {MAX_WORKERS} workers...\n")
    args_list = [(email, gmail_service, sheet) for email in emails]

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_single_email, args): args[0] for args in args_list}
        for future in as_completed(futures):
            try:
                outcome = future.result()
                email    = outcome["email"]
                severity = outcome["severity"]
                actions  = outcome["actions"]
                severity_icon = {"P1": "🚨", "P2": "⚠️", "P3": "📋", "P4": "📝"}.get(severity, "📝")
                print(f"  {severity_icon} [{severity}] {email['subject'][:50]}")
                print(f"     → {outcome['result']['category']} | Actions: {', '.join(actions)}")
            except Exception as e:
                logger.error("Future result failed", extra={"error": str(e)})

    # Final metrics summary
    elapsed = round(time.time() - metrics["start_time"], 2)
    avg_latency = round(sum(metrics["latencies"]) / max(len(metrics["latencies"]), 1), 3)

    print("\n" + "=" * 52)
    print("✅ TRIAGE COMPLETE")
    print(f"   Processed      : {metrics['total_processed']}/{len(emails)}")
    print(f"   P1 incidents   : {metrics['p1_count']}")
    print(f"   P2 warnings    : {metrics['p2_count']}")
    print(f"   API calls      : {metrics['api_calls']}")
    print(f"   Errors         : {metrics['total_errors']}")
    print(f"   Retries        : {metrics['total_retries']}")
    print(f"   Avg API latency: {avg_latency}s")
    print(f"   Total time     : {elapsed}s")

    logger.info("Triage run complete", extra={
        "processed": metrics["total_processed"],
        "p1_count": metrics["p1_count"],
        "errors": metrics["total_errors"],
        "retries": metrics["total_retries"],
        "avg_latency": avg_latency,
        "elapsed_seconds": elapsed,
        "api_calls": metrics["api_calls"]
    })


if __name__ == "__main__":
    main()