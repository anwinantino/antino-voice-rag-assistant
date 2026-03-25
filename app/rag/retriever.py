from app.ingestion.embedder import PipelineEmbedder

class UnifiedRetriever:
    def __init__(self):
        self.embedder = PipelineEmbedder()
        self.vector_store = self.embedder.vector_store

    def retrieve(self, query: str, query_type: str = "text", top_k: int = 3) -> list:
        """
        Retrieves context based on query type using metadata filtering.
        query_type can be 'text', 'image', or 'table'.
        """
        # We only pass filter if query_type is strictly one of the expected modalities,
        # otherwise we search across all.
        search_kwargs = {"k": top_k}
        if query_type in ["text", "image", "table"]:
            search_kwargs["filter"] = {"type": query_type}
            
        results = self.vector_store.similarity_search_with_score(
            query=query,
            **search_kwargs
        )
        return results
