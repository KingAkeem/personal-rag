import json
import os
import secrets
import subprocess
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import yaml
from gmail_ingest import GmailActions, REDIRECT_URI
from security_config import login_accounts, secret, index_name


class DeploymentTests(unittest.TestCase):
    def test_private_services_and_credentials(self):
        for gpu in ["amd", "nvidia"]:
            config = Path(__file__).resolve().parents[1] / f"docker-compose.{gpu}.yml"
            services = yaml.safe_load(config.read_text())["services"]
            self.assertNotIn("changeme", config.read_text().lower())
            published = {name: svc["ports"] for name, svc in services.items() if "ports" in svc}
            self.assertEqual(published, {"rag-app": ["127.0.0.1:7860:7860"]})
            self.assertEqual(services["elasticsearch"]["depends_on"]["config-check"]["condition"],
                             "service_completed_successfully")
            env = services["rag-app"]["environment"]
            self.assertFalse(any("ELASTIC_PASSWORD" in item or "KIBANA_PASSWORD" in item for item in env))
            self.assertTrue(any(item.startswith("ES_PASSWORD=${RAG_ES_PASSWORD:?") for item in env))

    def test_preflight_rejects_bad_credentials_before_database_bootstrap(self):
        command = [sys.executable, str(Path(__file__).resolve().parents[1] / "src/security_config.py")]
        env = {key: secrets.token_hex(32) for key in ("ELASTIC_PASSWORD", "KIBANA_PASSWORD", "RAG_ES_PASSWORD")}
        env["RAG_USERS"] = json.dumps({"tester": secrets.token_hex(32)})
        subprocess.run(command, env=env, check=True)
        for field in env:
            with self.subTest(field=field):
                invalid = {**env, field: "changeme"}
                result = subprocess.run(command, env=invalid, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(field.encode(), result.stderr)
        duplicated = {**env, "RAG_ES_PASSWORD": env["ELASTIC_PASSWORD"]}
        self.assertNotEqual(subprocess.run(command, env=duplicated, capture_output=True).returncode, 0)

    def test_invalid_configuration(self):
        for password in [None, "", "changeme", "replace-me" * 4]:
            with self.assertRaises(ValueError):
                secret("password", password)
        for accounts in ["", "{}", json.dumps({"a": "password"})]:
            with patch.dict(os.environ, RAG_USERS=accounts), self.assertRaises(ValueError):
                login_accounts()
        with patch.dict(os.environ, INDEX_NAME="documents*"), self.assertRaises(ValueError):
            index_name()


def browser(username, session_hash, token=None):
    return SimpleNamespace(username=username, session_hash=session_hash,
                           cookies={"access-token-test": token or secrets.token_hex(16)},
                           request=SimpleNamespace(app=SimpleNamespace(cookie_id="test")))


class GmailSessionTests(unittest.TestCase):
    def setUp(self):
        self.saved = []
        self.actions = GmailActions(lambda msg, owner: self.saved.append((owner, msg["id"])))
        self.alice = browser("alice", "first")
        self.bob = browser("bob", "second")
        self.client_json = json.dumps({"installed": {"client_id": "test", "client_secret": "test"}})
        self.addCleanup(self.actions.sessions.disconnect, self.alice)
        self.addCleanup(self.actions.sessions.disconnect, self.bob)

    def authorize(self, req):
        flow = Mock(credentials=req.username)
        state = secrets.token_urlsafe()
        flow.authorization_url.return_value = ("https://accounts.google.com", state)
        with patch("gmail_ingest.Flow.from_client_config", return_value=flow):
            self.actions.authorize(self.client_json, req)
        self.actions.exchange(f"{REDIRECT_URI}?state={state}&code=test", req)

    def test_two_active_sessions_ingest_only_their_own_mail(self):
        self.authorize(self.alice)
        for request in [self.bob, browser("bob", "first"),
                        browser("alice", "second"), browser("alice", "first"),
                        SimpleNamespace(username=None, session_hash="first")]:
            with self.assertRaises(PermissionError):
                self.actions.fetch("", 1, request)
            with self.assertRaises(PermissionError):
                self.actions.exchange("", request)
        self.authorize(self.bob)
        barrier = threading.Barrier(2)

        def list_ids(service, *_):
            barrier.wait(timeout=5)
            return [service]

        with patch("gmail_ingest.build", side_effect=lambda *_, credentials: credentials), \
             patch("gmail_ingest._list_message_ids", side_effect=list_ids), \
             patch("gmail_ingest._fetch_messages", side_effect=lambda _, ids: [{"id": ids[0]}]), \
             ThreadPoolExecutor(2) as pool:
            self.assertEqual(list(pool.map(lambda req: self.actions.fetch("", 1, req),
                                           (self.alice, self.bob))), ["Ingested 1 messages."] * 2)
        self.assertCountEqual(self.saved, [("alice", "alice"), ("bob", "bob")])
        self.actions.sessions.disconnect(self.alice)
        with self.assertRaises(PermissionError):
            self.actions.fetch("", 1, self.alice)
        self.assertEqual(self.actions.sessions.get(self.actions.sessions.key(self.bob), "credentials"), "bob")

    def test_expiry_removes_credentials_without_another_request(self):
        self.actions.sessions.ttl = 0.1
        self.authorize(self.alice)
        timer = self.actions.sessions.entries[self.actions.sessions.key(self.alice)]["timer"]
        timer.join(timeout=2)
        self.assertFalse(self.actions.sessions.entries)
