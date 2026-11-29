import time
from typing import Dict, Any, List, Optional
from .storage import VectorStorage, DocumentChunk, SearchResult

class ElasticsearchStorage(VectorStorage):
    """Elasticsearch implementation with enhanced search capabilities"""
    
    def __init__(self, 
                 index_name: str, 
                 es_client: Any,
                 embedding_dim: int = 768,
                 **kwargs):
        super().__init__(index_name, embedding_dim, **kwargs)
        self.es_client = es_client
    
    def initialize(self) -> bool:
        """Verify the provisioned index and its owner and vector mappings"""
        try:
            mappings = self.es_client.indices.get_mapping(index=self.index_name)
            properties = mappings[self.index_name]["mappings"].get("properties", {})
            for field in ("content_embedding", "filename_embedding", "combined_embedding"):
                current_dim = properties.get(field, {}).get("dims")
                if current_dim is not None and current_dim != self.embedding_dim:
                    raise ValueError(
                        f"Index {self.index_name!r} uses {current_dim}-dimension vectors "
                        f"but the selected provider uses {self.embedding_dim}. "
                        "Set INDEX_NAME to a new index and re-ingest documents."
                    )
            if properties.get("owner", {}).get("type") != "keyword":
                raise ValueError("Run index provisioning to install the owner mapping")

            self._initialized = True
            return True
        except Exception as e:
            print(f"Error initializing Elasticsearch index: {e}")
            return False
    
    def store_document(self, content: str, filename: str, get_embedding_fn: callable, 
                      chunk_size: int = 500, overlap: int = 50, 
                      include_filename_in_search: bool = True, *, owner: str) -> str:
        """Store document with optional filename inclusion in search"""
        chunks = self.chunk_text(content, chunk_size, overlap)
        
        for chunk in chunks:
            chunk.filename = filename
            
            # Generate different embedding strategies
            chunk.content_embedding = get_embedding_fn(chunk.content)
            chunk.filename_embedding = get_embedding_fn(filename)
            
            # Combined embedding for hybrid search
            if include_filename_in_search:
                combined_text = f"Filename: {filename}\nContent: {chunk.content}"
                chunk.combined_embedding = get_embedding_fn(combined_text)
            else:
                chunk.combined_embedding = chunk.content_embedding
        
        stored_count = self.store_chunks(chunks, get_embedding_fn, owner=owner)
        return f"Indexed {stored_count} chunks from {filename}"
    
    def store_chunks(self, chunks: List[DocumentChunk], get_embedding_fn: callable, *, owner: str) -> int:
        """Store chunks with multiple embedding strategies"""
        if not owner:
            raise ValueError("A document owner is required")
        stored_count = 0
        
        for chunk in chunks:
            try:
                doc = {
                    "owner": owner,
                    "content": chunk.content,
                    "filename": chunk.filename,
                    "content_embedding": chunk.content_embedding,
                    "filename_embedding": getattr(chunk, 'filename_embedding', []),
                    "combined_embedding": getattr(chunk, 'combined_embedding', chunk.content_embedding),
                    "chunk_index": chunk.chunk_index,
                    "chunk_id": chunk.chunk_id,
                    "metadata": chunk.metadata,
                    "timestamp": time.time() * 1000
                }
                
                self.es_client.index(index=self.index_name, document=doc, op_type="create")
                stored_count += 1
            except Exception as e:
                print(f"Error storing chunk {chunk.chunk_id}: {e}")
        
        return stored_count
    
    def search_similar(self, query: str, get_embedding_fn: callable, 
                      k: int = 3, filters: Optional[Dict[str, Any]] = None,
                      search_type: str = "combined", *, owner: str) -> List[SearchResult]:
        """Enhanced search with multiple strategies"""
        
        if not owner:
            raise ValueError("A document owner is required")
        filters = {**(filters or {}), "owner": owner}
        if search_type == "filename_text":
            return self._search_filename_text(query, k, filters)
        field = {"filename_only": "filename_embedding", "content_only": "content_embedding"}.get(
            search_type, "combined_embedding"
        )
        return self._vector_search(get_embedding_fn(query), field, k, filters)

    def _search_filename_text(self, query: str, k: int, filters: Dict[str, Any]) -> List[SearchResult]:
        try:
            base_query = {"bool": {
                "must": [{"match": {"filename": query}}],
                "filter": [{"term": {key: value}} for key, value in filters.items()],
            }}
            response = self.es_client.search(
                index=self.index_name,
                body={
                    "size": k, 
                    "query": base_query,
                    "sort": [{"_score": {"order": "desc"}}],
                    "_source": True
                }
            )
            
            return [SearchResult(
                content=hit["_source"]["content"],
                filename=hit["_source"]["filename"],
                score=hit["_score"],
                chunk_index=hit["_source"].get("chunk_index", 0),
                metadata=hit["_source"].get("metadata", {}),
                chunk_id=hit["_source"].get("chunk_id")
            ) for hit in response["hits"]["hits"]]
        except Exception as e:
            print(f"Filename text search error: {e}")
            return []
    
    def _vector_search(self, query_embedding: List[float], field: str,
                       k: int, filters: Dict[str, Any]) -> List[SearchResult]:
        if not query_embedding:
            return []

        filter_query = {"bool": {"filter": [{"term": {key: value}} for key, value in filters.items()]}}
        script_query = {
            "script_score": {
                "query": filter_query,
                "script": {
                    "source": f"cosineSimilarity(params.query_vector, '{field}') + 1.0",
                    "params": {"query_vector": query_embedding}
                }
            }
        }
        
        try:
            response = self.es_client.search(
                index=self.index_name,
                body={"size": k, "query": script_query, "_source": True}
            )
            
            return [SearchResult(
                content=hit["_source"]["content"],
                filename=hit["_source"]["filename"],
                score=hit["_score"],
                chunk_index=hit["_source"].get("chunk_index", 0),
                metadata=hit["_source"].get("metadata", {}),
                chunk_id=hit["_source"].get("chunk_id")
            ) for hit in response["hits"]["hits"]]
        except Exception as e:
            print(f"Vector search error ({field}): {e}")
            return []
    
    def hybrid_search(self, query: str, get_embedding_fn: callable, 
                     k: int = 3, content_weight: float = 0.7, 
                     filename_weight: float = 0.3, *, owner: str) -> List[SearchResult]:
        """Combine vector and text search for best results"""
        # Get content-based results
        content_results = self.search_similar(query, get_embedding_fn, k*2, search_type="content_only", owner=owner)
        
        # Get filename-based results
        filename_results = self.search_similar(query, get_embedding_fn, k*2, search_type="filename_text", owner=owner)
        
        # Combine and re-rank
        all_results = {}
        for result in content_results:
            key = result.chunk_id
            if key not in all_results:
                all_results[key] = result
                all_results[key].score = result.score * content_weight
            else:
                all_results[key].score += result.score * content_weight
        
        for result in filename_results:
            key = result.chunk_id
            if key not in all_results:
                all_results[key] = result
                all_results[key].score = result.score * filename_weight
            else:
                all_results[key].score += result.score * filename_weight
        
        # Return top k results
        sorted_results = sorted(all_results.values(), key=lambda x: x.score, reverse=True)
        return sorted_results[:k]

    def delete_document(self, filename: str, *, owner: str) -> bool:
        """Delete all chunks of a specific document"""
        try:
            response = self.es_client.delete_by_query(
                index=self.index_name,
                body={"query": {"bool": {"filter": [{"term": {"filename.keyword": filename}}, {"term": {"owner": owner}}]}}}
            )
            return response["deleted"] > 0
        except Exception as e:
            print(f"Error deleting document {filename}: {e}")
            return False
    
    def get_document_chunks(self, filename: str, *, owner: str) -> List[DocumentChunk]:
        """Retrieve all chunks of a specific document"""
        try:
            response = self.es_client.search(
                index=self.index_name,
                body={
                    "query": {"bool": {"filter": [{"term": {"filename.keyword": filename}}, {"term": {"owner": owner}}]}},
                    "sort": [{"chunk_index": {"order": "asc"}}],
                    "size": 1000
                }
            )
            
            return [DocumentChunk(
                content=hit["_source"]["content"],
                filename=hit["_source"]["filename"],
                chunk_index=hit["_source"]["chunk_index"],
                embedding=hit["_source"].get("embedding"),
                metadata=hit["_source"].get("metadata", {}),
                chunk_id=hit["_source"].get("chunk_id")
            ) for hit in response["hits"]["hits"]]
        except Exception as e:
            print(f"Error retrieving document chunks: {e}")
            return []
    
    def health_check(self) -> bool:
        """Check if Elasticsearch is healthy"""
        try:
            return self.es_client.ping()
        except:
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get Elasticsearch index statistics"""
        try:
            stats = self.es_client.indices.stats(index=self.index_name)
            count = self.es_client.count(index=self.index_name)
            
            return {
                "document_count": count["count"],
                "index_size_bytes": stats["indices"][self.index_name]["total"]["store"]["size_in_bytes"],
                "health": "healthy" if self.health_check() else "unhealthy"
            }
        except Exception as e:
            return {"error": str(e)}
