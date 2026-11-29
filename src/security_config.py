import json
import os
import re


def secret(name, value):
    if not isinstance(value, str) or len(value.strip()) < 24 or value.lower().startswith(
        ("changeme", "change-me", "replace-me", "your-password", "password")
    ):
        raise ValueError(f"{name} requires a unique secret of at least 24 characters")
    return value


def index_name():
    name = os.getenv("INDEX_NAME", "personal_documents")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,254}", name):
        raise ValueError("INDEX_NAME must name one concrete lowercase index")
    return name


def login_accounts():
    try:
        users = json.loads(os.environ.get("RAG_USERS", ""))
    except ValueError:
        raise ValueError("Set RAG_USERS to a JSON object of usernames and passwords") from None
    if not isinstance(users, dict) or not users:
        raise ValueError("RAG_USERS requires at least one login")
    for user, password in users.items():
        if not re.fullmatch(r"[A-Za-z0-9_.@-]{1,128}", user):
            raise ValueError("Invalid RAG_USERS username")
        secret("RAG_USERS password", password)
    return list(users.items())


def owner(request):
    if not request or not request.username:
        raise PermissionError("Sign in to access documents")
    return request.username


def service_passwords():
    values = [secret(key, os.getenv(key)) for key in
              ("ELASTIC_PASSWORD", "RAG_ES_PASSWORD", "KIBANA_PASSWORD")]
    if len(set(values)) != len(values):
        raise ValueError("Use different passwords for each service")
    return values


if __name__ == "__main__":
    # Validate before Elasticsearch can persist its bootstrap administrator password.
    passwords = service_passwords() + [password for _, password in login_accounts()]
    if len(set(passwords)) != len(passwords):
        raise ValueError("Give every service and login its own password")
    index_name()
