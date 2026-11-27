"""Flag alerts: webhook, SMTP email, or a log line when neither is configured."""

from __future__ import annotations

import json
import os
import smtplib
import urllib.error
import urllib.request
from email.message import EmailMessage
from pathlib import Path


def _append_log(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def _post_webhook(url: str, payload: dict) -> None:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        if response.status >= 400:
            raise RuntimeError(f"webhook status {response.status}")


def _send_email(payload: dict) -> None:
    host = os.environ["ALERT_SMTP_HOST"]
    port = int(os.environ.get("ALERT_SMTP_PORT", "25"))
    sender = os.environ.get("ALERT_EMAIL_FROM", "brain-tumor-demo@localhost")
    recipient = os.environ["ALERT_EMAIL_TO"]
    message = EmailMessage()
    message["Subject"] = "[not for clinical use] flagged MRI slice"
    message["From"] = sender
    message["To"] = recipient
    message.set_content(
        "This is a research-demo flag, not a clinical alert.\n\n" + json.dumps(payload, indent=2)
    )
    with smtplib.SMTP(host, port, timeout=10) as smtp:
        if os.environ.get("ALERT_SMTP_STARTTLS") == "1":
            smtp.starttls()
        user = os.environ.get("ALERT_SMTP_USER")
        password = os.environ.get("ALERT_SMTP_PASSWORD")
        if user and password:
            smtp.login(user, password)
        smtp.send_message(message)


def send_alert(payload: dict, log_path: str | Path) -> dict:
    """Deliver a flag. Webhook and email run only when their env vars are set.

    A missing or failing channel is written to ``log_path`` and does not raise.
    """
    path = Path(log_path)
    body = dict(payload)
    body["not_for_clinical_use"] = True
    _append_log(path, {"event": "alert", "payload": body})
    result = {
        "not_for_clinical_use": True,
        "log": str(path),
        "webhook": "skipped",
        "email": "skipped",
        "channel": "log",
    }
    webhook = os.environ.get("ALERT_WEBHOOK_URL", "").strip()
    if webhook:
        try:
            _post_webhook(webhook, body)
            result["webhook"] = "sent"
            result["channel"] = "webhook"
        except (urllib.error.URLError, TimeoutError, RuntimeError, OSError) as exc:
            result["webhook"] = "failed"
            result["webhook_error"] = str(exc)
            _append_log(path, {"event": "webhook_failed", "error": str(exc)})
    email_ready = bool(os.environ.get("ALERT_SMTP_HOST") and os.environ.get("ALERT_EMAIL_TO"))
    if email_ready:
        try:
            _send_email(body)
            result["email"] = "sent"
            if result["channel"] == "log":
                result["channel"] = "email"
        except (smtplib.SMTPException, OSError, KeyError) as exc:
            result["email"] = "failed"
            result["email_error"] = str(exc)
            _append_log(path, {"event": "email_failed", "error": str(exc)})
    if result["webhook"] != "sent" and result["email"] != "sent":
        result["channel"] = "log"
        result["fallback"] = "log"
    return result
