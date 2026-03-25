from app.utils.helpers import GraphState
from app.rag.retriever import UnifiedRetriever

retriever = UnifiedRetriever()

def retrieval_node(state: GraphState) -> GraphState:
    """Uses Pinecone Hybrid Search and filters by query_type."""
    print("---RETRIEVAL AGENT---")
    
    if state.get("error"):
        return state
        
    query = state.get("query")
    query_type = state.get("query_type", "text")
    
    try:
        results = retriever.retrieve(query=query, query_type=query_type, top_k=3)
        if results:
            context_str = "\n".join([f"Source: {res[0].metadata.get('source', 'Unknown')}\nContent: {res[0].page_content}" for res in results])
            state["context"] = context_str
            state["top_score"] = float(results[0][1])
        else:
            state["context"] = ""
            state["top_score"] = 0.0
    except Exception as e:
        print(f"Retrieval error: {e}")
        state["context"] = ""
        state["top_score"] = 0.0
        
    return state
