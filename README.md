# AI Email Triage & Incident Response System

Enterprise-grade email triage system built with Python and Claude AI.
Connects directly to Gmail, classifies emails by urgency using dual-model
AI routing, triggers Slack incident alerts, sends automated replies with
incident reference numbers, and logs everything to Google Sheets.

## What it does
- Reads unread emails from Gmail inbox in real time
- Classifies each email: URGENT / FOLLOW_UP / FYI / IGNORE using Claude AI
- Scores severity P1–P4 using keyword detection — zero extra API cost
- P1 incidents trigger immediate Slack alert to on-call engineer
- Auto-reply sent to sender with incident reference number
- Full audit trail logged to Google Sheets with latency metrics
- Processes emails concurrently — scales to high volume inboxes
- Retries automatically on API failures with exponential backoff

## Tech stack
Python · Anthropic Claude API (Haiku + Sonnet) · Gmail API ·
Slack Webhooks · Google Sheets API · ThreadPoolExecutor ·
JSON structured logging

## Architecture highlights
- Dual-model routing: Haiku for classification, Sonnet for URGENT replies
- P1–P4 severity scoring — no extra API call needed
- Exponential backoff retry on all external calls
- JSON structured logs compatible with Cloud Logging, Datadog, ELK
- Each service fails independently — one failure never crashes the system

## Deployment
Currently runs locally. Cloud deployment to Oracle Cloud Infrastructure
(OCI) in progress — leveraging OCI DevOps and Architect certifications.

## Built by
Cynthia Macharia — AI Automation Engineer
OCI Certified DevOps Professional | OCI Architect Associate | OCI GenAI Professional
[LinkedIn] | [Portfolio]
