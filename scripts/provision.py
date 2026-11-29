"""One-shot administrator entry point, mounted only in the setup container."""
import os

from elasticsearch import Elasticsearch
from security_config import index_name, service_passwords


def provision(es, index, dimension, app_password, kibana_password):
    vector = {"type": "dense_vector", "dims": dimension, "index": True, "similarity": "cosine"}
    properties = {
        "owner": {"type": "keyword"},
        "content": {"type": "text"},
        "filename": {"type": "text", "fields": {"keyword": {"type": "keyword"}}},
        "filename_embedding": vector,
        "content_embedding": vector,
        "combined_embedding": vector,
        "chunk_index": {"type": "integer"},
        "chunk_id": {"type": "keyword"},
        "metadata": {"type": "object"},
        "timestamp": {"type": "date"},
    }
    if es.indices.exists(index=index):
        mapping = es.indices.get_mapping(index=index)
        if list(mapping) != [index]:
            raise ValueError("INDEX_NAME must be a concrete index")
        es.indices.put_mapping(index=index, properties=properties)
    else:
        es.indices.create(index=index, mappings={"properties": properties})
    es.security.put_role(name="rag_writer", cluster=[], indices=[
        {"names": [index], "privileges": ["view_index_metadata", "create_doc", "read"]}
    ])
    es.security.put_user(username="rag_app", password=app_password, roles=["rag_writer"])
    es.security.change_password(username="kibana_system", password=kibana_password)


if __name__ == "__main__":
    passwords = service_passwords()
    es = Elasticsearch(os.getenv("ES_URL", "http://elasticsearch:9200"),
                       basic_auth=("elastic", passwords[0]))
    provision(es, index_name(), int(os.getenv("EMBEDDING_DIM", "768")), *passwords[1:])
