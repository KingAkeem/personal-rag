"""Run against a disposable, secured Elasticsearch via scripts/test-security.sh."""
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from elasticsearch import Elasticsearch, AuthorizationException
from gradio_client import Client, handle_file
from urllib.parse import parse_qs, urlsplit
from google_auth_oauthlib.flow import Flow
from gmail_ingest import REDIRECT_URI
from storage import create_storage


class SecurityIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = "rag-test-" + secrets.token_hex(6)
        cls.url = os.environ["ES_URL"]
        cls.admin = Elasticsearch(cls.url, basic_auth=("elastic", os.environ["ELASTIC_PASSWORD"]))
        password = secrets.token_hex(24)
        cls.users = {user: secrets.token_hex(24) for user in ("alice", "bob")}
        with socket.socket() as port:
            port.bind(("127.0.0.1", 0))
            ui_port = port.getsockname()[1]
        env = patch.dict(os.environ, INDEX_NAME=cls.index, ES_PASSWORD=password, EMBEDDING_DIM="2",
                         RAG_USERS=json.dumps(cls.users), GRADIO_SERVER_PORT=str(ui_port))
        env.start()
        cls.addClassCleanup(env.stop)
        # Repeat provisioning to exercise restart with persisted data.
        kibana_password = secrets.token_hex(24)
        for _ in range(2):
            subprocess.run([sys.executable, "scripts/provision.py"], check=True, env={
                **os.environ, "RAG_ES_PASSWORD": password, "KIBANA_PASSWORD": kibana_password,
            })
        cls.admin.index(index=cls.index, document={"content": "legacy", "filename": "legacy",
                                                  "combined_embedding": [1., 0.]}, refresh=True)
        cls.storage = create_storage("elasticsearch", host=cls.url, index_name=cls.index,
                                     embedding_dim=2, password=password)
        import main
        mocks = [patch.object(main, "get_embedding", return_value=[1., 0.]),
                 patch("llm.ollama.generate", return_value=[{"response": "answer"}])]
        for mock in mocks:
            mock.start()
            cls.addClassCleanup(mock.stop)
        _, cls.ui, _ = main.launch(prevent_thread_lock=True, quiet=True)
        cls.addClassCleanup(main.app.close)

    def tearDown(self):
        self.admin.delete_by_query(index=self.index, query={"exists": {"field": "owner"}}, refresh=True)

    def test_gmail_callbacks(self):
        clients = {user: Client(self.ui, auth=(user, password), verbose=False)
                   for user, password in self.users.items()}
        self.addCleanup(lambda: [client.close() for client in clients.values()])
        client_json = json.dumps({"installed": {"client_id": "test-id", "client_secret": "test-secret"}})

        def exchange(flow, code):
            flow.oauth2session.token = {"access_token": code, "token_type": "Bearer", "expires_at": time.time() + 3600}

        with patch.object(Flow, "fetch_token", exchange), \
             patch("gmail_ingest.build", side_effect=lambda *_, credentials: credentials.token), \
             patch("gmail_ingest._list_message_ids", side_effect=lambda service, *_: [service]), \
             patch("gmail_ingest._fetch_messages", side_effect=lambda _, ids: [
                 {"id": "shared-id", "text": ids[0] + " mailbox", "subject": "mail"}]):
            for user, client in clients.items():
                url, _ = client.predict(client_json, api_name="/authorize")
                params = parse_qs(urlsplit(url).query)
                self.assertIn("code_challenge", params)
                redirect = f"{REDIRECT_URI}?state={params['state'][0]}&code={user}"
                client.predict(redirect, api_name="/exchange")
            for client in clients.values():
                status = client.predict("", 1, api_name="/fetch")
                self.assertIn("Ingested 1", status)
        self.admin.indices.refresh(index=self.index)
        for user, client in clients.items():
            mail = [hit for hit in client.predict("mail", api_name="/search_docs")
                    if hit["filename"] == "gmail:shared-id"]
            self.assertEqual(len(mail), 1)
            self.assertIn(user + " mailbox", mail[0]["content"])

    def test_role_and_cross_index_boundary(self):
        es = self.storage.es_client
        index = self.index + "-unrelated"
        self.admin.indices.create(index=index)
        with self.assertRaises(AuthorizationException):
            es.search(index=index, query={"match_all": {}})
        privileges = es.security.has_privileges(cluster=["manage", "manage_security"],
                                                 index=[{"names": [self.index], "privileges":
                                                         ["read", "create_doc", "delete_index", "manage"]}])
        self.assertFalse(any(privileges["cluster"].values()))
        self.assertEqual(privileges["index"][self.index], {
            "read": True, "create_doc": True, "delete_index": False, "manage": False})

    def test_uploaded_files_require_their_owner(self):
        with httpx.Client(base_url=self.ui) as alice, httpx.Client(base_url=self.ui) as bob:
            for user, client in (("alice", alice), ("bob", bob)):
                client.post("/login", data={"username": user, "password": self.users[user]}).raise_for_status()
            reply = alice.post("/gradio_api/upload", files={"files": ("notes.txt", b"private notes")})
            reply.raise_for_status()
            path, = reply.json()
            for prefix in ("/gradio_api/file=", "/gradio_api/file/"):
                self.assertEqual(alice.get(prefix + path).content, b"private notes")
                self.assertEqual(bob.get(prefix + path).status_code, 404)

    def test_authenticated_upload_search_and_chat(self):
        # The actual authenticated prediction routes and server-request injection.
        for endpoint in ("process_file", "search_docs", "respond", "fetch"):
            reply = httpx.post(self.ui + "gradio_api/call/" + endpoint, json={"data": []})
            self.assertEqual(reply.status_code, 401, endpoint)
        clients = {user: Client(self.ui, auth=(user, password), verbose=False)
                   for user, password in self.users.items()}
        self.addCleanup(lambda: [client.close() for client in clients.values()])
        with tempfile.TemporaryDirectory() as tmp:
            for user, client in clients.items():
                path = Path(tmp, user, "same.txt")
                path.parent.mkdir()
                path.write_text(user + " private text")
                result = client.predict([handle_file(str(path))], api_name="/process_file")
                self.assertIn("Indexed 1 chunks", result)
        self.admin.indices.refresh(index=self.index)
        for user, client in clients.items():
            content = user + " private text"
            result = client.predict("same", api_name="/search_docs")
            self.assertEqual([hit["content"] for hit in result], [content])
            history, _ = client.predict("question", [], 3, api_name="/respond")
            self.assertIn("same.txt", str(history))
            import llm
            self.assertIn(content, llm.ollama.generate.call_args.kwargs["prompt"])
            other = "bob" if user == "alice" else "alice"
            self.assertNotIn(other + " private text", llm.ollama.generate.call_args.kwargs["prompt"])
            for strategy in ["combined", "content_only", "filename_only", "filename_text"]:
                hits = self.storage.search_similar("same.txt", lambda _: [1., 0.], owner=user,
                                                  search_type=strategy, filters={"owner": other})
                self.assertEqual([hit.content for hit in hits], [content])
            hits = self.storage.hybrid_search("same", lambda _: [1., 0.], owner=user)
            self.assertEqual([hit.content for hit in hits], [content])


if __name__ == "__main__":
    unittest.main(verbosity=2)
