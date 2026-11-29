# gmail_ingest.py
import base64
import hashlib
import json
import re
import threading
import time
from urllib.parse import urlsplit, parse_qs
from typing import List, Tuple, Dict, Optional

import gradio as gr
from bs4 import BeautifulSoup

from googleapiclient.discovery import build
from google_auth_oauthlib.flow import Flow

from security_config import owner

# ===== Gmail OAuth / Fetch Helpers =====
GMAIL_SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]

def _html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    return soup.get_text(separator="\n", strip=True)

def _clean_text(s: str) -> str:
    s = s.replace("\r", "")
    s = re.sub(r"\n{3,}", "\n\n", s)  # collapse big gaps
    return "\n".join(line.rstrip() for line in s.splitlines()).strip()

def _list_message_ids(service, max_results: int, query: Optional[str]) -> List[str]:
    ids, next_page = [], None
    while len(ids) < max_results:
        resp = service.users().messages().list(
            userId="me",
            q=query or "",
            maxResults=min(100, max_results - len(ids)),
            pageToken=next_page
        ).execute()
        ids.extend([m["id"] for m in resp.get("messages", [])])
        next_page = resp.get("nextPageToken")
        if not next_page:
            break
    return ids

def _extract_text_and_attachments(service, msg_dict) -> Tuple[str, List[Tuple[str, bytes]]]:
    attachments: List[Tuple[str, bytes]] = []

    def walk_parts(parts):
        chunks = []
        for p in parts:
            mime = p.get("mimeType", "")
            body = p.get("body", {})
            data = body.get("data")
            att_id = body.get("attachmentId")
            filename = p.get("filename") or ""
            if filename and att_id:
                att = service.users().messages().attachments().get(
                    userId="me", messageId=msg_dict["id"], id=att_id
                ).execute()
                attachments.append((filename, base64.urlsafe_b64decode(att["data"])))
            elif mime == "text/plain" and data:
                text = base64.urlsafe_b64decode(data).decode("utf-8", errors="ignore")
                chunks.append(text)
            elif mime == "text/html" and data:
                html = base64.urlsafe_b64decode(data).decode("utf-8", errors="ignore")
                chunks.append(_html_to_text(html))
            elif mime.startswith("multipart/") and "parts" in p:
                chunks.append(walk_parts(p["parts"]))
        return "\n".join([c for c in chunks if c])

    payload = msg_dict.get("payload", {})
    text = ""
    if payload.get("mimeType", "").startswith("multipart/") and payload.get("parts"):
        text = walk_parts(payload["parts"])
    else:
        body_data = payload.get("body", {}).get("data")
        if body_data:
            if payload.get("mimeType") == "text/html":
                html = base64.urlsafe_b64decode(body_data).decode("utf-8", errors="ignore")
                text = _html_to_text(html)
            else:
                text = base64.urlsafe_b64decode(body_data).decode("utf-8", errors="ignore")
    return _clean_text(text), attachments

def _fetch_messages(service, message_ids: List[str]) -> List[Dict]:
    out = []
    for mid in message_ids:
        m = service.users().messages().get(userId="me", id=mid, format="full").execute()
        headers = {h["name"].lower(): h["value"] for h in m.get("payload", {}).get("headers", [])}
        text, attachments = _extract_text_and_attachments(service, m)
        out.append({
            "id": m["id"],
            "threadId": m.get("threadId"),
            "from": headers.get("from"),
            "to": headers.get("to"),
            "subject": headers.get("subject", "") or "(no subject)",
            "date": headers.get("date"),
            "labels": m.get("labelIds", []),
            "snippet": m.get("snippet", ""),
            "text": text,
            "attachments": attachments,  # list[(filename, bytes)]
        })
    return out

class GmailSessions:
    """Hold OAuth material only in memory, keyed by authenticated login and browser session."""

    def __init__(self, ttl=1800):
        self.ttl = ttl
        self.entries = {}
        self.lock = threading.RLock()

    @staticmethod
    def key(request):
        username = owner(request)
        if not request.session_hash:
            raise PermissionError("A browser session is required")
        cookie_id = request.request.app.cookie_id
        token = (request.cookies.get(f"access-token-{cookie_id}")
                 or request.cookies.get(f"access-token-unsecure-{cookie_id}"))
        if not token:
            raise PermissionError("A signed-in browser session is required")
        return username, request.session_hash, hashlib.sha256(token.encode()).digest()

    def clear(self, key):
        with self.lock:
            entry = self.entries.pop(key, None)
            if entry:
                entry["timer"].cancel()

    def set(self, key, **values):
        with self.lock:
            self.clear(key)
            deadline = time.monotonic() + self.ttl

            def expire():
                with self.lock:
                    current = self.entries.get(key)
                    if current and current["deadline"] == deadline:
                        self.clear(key)

            timer = threading.Timer(self.ttl, expire)
            timer.daemon = True
            self.entries[key] = dict(values, timer=timer, deadline=deadline)
            timer.start()

    def get(self, key, field):
        with self.lock:
            entry = self.entries.get(key)
            if entry and time.monotonic() < entry["deadline"] and field in entry:
                return entry[field]
            raise PermissionError("Authorize Gmail in this browser session first")

    def disconnect(self, request: gr.Request):
        if request and request.username and request.session_hash:
            self.clear(self.key(request))


REDIRECT_URI = "http://127.0.0.1:53682/"


class GmailActions:
    def __init__(self, store_email):
        self.sessions = GmailSessions()
        self.store_email = store_email

    def authorize(self, client_json, request: gr.Request):
        key = self.sessions.key(request)
        self.sessions.clear(key)
        try:
            client = json.loads(client_json)["installed"]
            config = {"installed": {
                "client_id": client["client_id"],
                "client_secret": client["client_secret"],
                "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                "token_uri": "https://oauth2.googleapis.com/token",
            }}
            flow = Flow.from_client_config(config, scopes=GMAIL_SCOPES,
                                           redirect_uri=REDIRECT_URI, autogenerate_code_verifier=True)
            url, state = flow.authorization_url(prompt="consent", access_type="offline")
        except (ValueError, KeyError, TypeError):
            raise gr.Error("Paste a Google Desktop OAuth client configuration") from None
        self.sessions.set(key, pending=(flow, state))
        return url, ""

    def exchange(self, redirect, request: gr.Request):
        key = self.sessions.key(request)
        flow, state = self.sessions.get(key, "pending")
        location = urlsplit(redirect.strip())
        params = parse_qs(location.query)
        if (location._replace(query="", fragment="").geturl() != REDIRECT_URI
                or params.get("state") != [state] or len(params.get("code", [])) != 1):
            raise gr.Error("Use the redirect URL from this authorization")
        try:
            flow.fetch_token(code=params["code"][0])
        except Exception:
            raise gr.Error("Google declined the code. Start authorization again.") from None
        with self.sessions.lock:
            if self.sessions.get(key, "pending")[0] is not flow:
                raise PermissionError("Authorization was replaced")
            self.sessions.set(key, credentials=flow.credentials)
        return "Authorized for this session.", ""

    def fetch(self, query, maximum, request: gr.Request):
        key = self.sessions.key(request)
        credentials = self.sessions.get(key, "credentials")
        service = build("gmail", "v1", credentials=credentials)
        ids = _list_message_ids(service, int(maximum), query)
        total = 0
        for start in range(0, len(ids), 50):
            if self.sessions.get(key, "credentials") is not credentials:
                raise PermissionError("Authorization was replaced")
            for message in _fetch_messages(service, ids[start:start + 50]):
                self.store_email(message, key[0])
                total += 1
        return f"Ingested {total} messages."


def add_gmail_tab(store_email_fn, default_query):
    actions = GmailActions(store_email_fn)
    with gr.Tab("Gmail"):
        client = gr.Textbox(type="password", label="Paste Google Desktop OAuth client JSON")
        authorize = gr.Button("1. Authorize Gmail")
        url = gr.Textbox(label="Open this Google authorization URL", interactive=False)
        redirect = gr.Textbox(type="password", label="Paste the complete localhost redirect URL",
                              info="After consent, copy the address from the browser, even if the page cannot load.")
        exchange = gr.Button("2. Complete authorization")
        query = gr.Textbox(label="Gmail search query", value=default_query)
        maximum = gr.Slider(1, 2000, value=200, step=1, label="Max emails")
        fetch = gr.Button("3. Fetch and ingest")
        result = gr.Textbox(label="Status", interactive=False)
        authorize.click(actions.authorize, client, [url, client])
        exchange.click(actions.exchange, redirect, [result, redirect])
        fetch.click(actions.fetch, [query, maximum], result)
    return actions.sessions.disconnect
