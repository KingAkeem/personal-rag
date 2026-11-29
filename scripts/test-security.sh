#!/usr/bin/env bash
# Disposable integration test. Run from the repository root with requirements installed.
set -eu
export ELASTIC_PASSWORD=$(openssl rand -hex 24)
container=$(docker run --rm -d -p 127.0.0.1::9200 -e ELASTIC_PASSWORD \
  -e discovery.type=single-node -e xpack.security.enabled=true \
  -e xpack.security.http.ssl.enabled=false -e xpack.security.enrollment.enabled=false \
  -e 'ES_JAVA_OPTS=-Xms512m -Xmx512m' docker.elastic.co/elasticsearch/elasticsearch:8.13.0)
trap 'docker stop "$container" >/dev/null' EXIT
export ES_URL="http://$(docker port "$container" 9200/tcp)"
curl --fail --silent --show-error --retry 60 --retry-delay 2 --retry-all-errors \
  -u "elastic:$ELASTIC_PASSWORD" "$ES_URL/_security/_authenticate" >/dev/null
PYTHONPATH=src:. "${PYTHON:-python}" tests/integration_security.py
