from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END
from app.models.ollama import get_llm
from app.ingestion.embedder import PipelineEmbedder

class GraphState(TypedDict):
    query: str
    query_type: Optional[str]
    context: Optional[str]
    error: Optional[str]

# Global singletons
embedder = PipelineEmbedder()
vector_store = embedder.vector_store
retriever = vector_store.as_retriever(search_kwargs={"k": 4})

def router_node(state: GraphState) -> GraphState:
    """Analyze query to route or bypass."""
    query = state.get("query", "").lower()
    
    # Fast bypass for greetings
    greetings = ["hi", "hello", "hey", "how are you", "is it working", "are you working"]
    if any(g == query.strip("?.!") for g in greetings) or any(g in query for g in greetings):
        state["query_type"] = "greeting"
        state["context"] = "Hello! I am your Antino AI Assistant. I am working perfectly and ready to help you!"
    else:
        state["query_type"] = "retrieval"
        
    return state

def retrieval_node(state: GraphState) -> GraphState:
    """Invokes Pinecone Vector Store if query type warrants it."""
    if state.get("query_type") == "greeting":
        return state # Bypass retrieval if casual greeting
        
    docs = retriever.invoke(state.get("query", ""))
    context = "\n\n".join(doc.page_content for doc in docs)
    state["context"] = context.strip() if context.strip() else ""
    return state

# --- Compile The Graph ---
workflow = StateGraph(GraphState)
workflow.add_node("router", router_node)
workflow.add_node("retriever", retrieval_node)
workflow.add_edge("router", "retriever")
workflow.add_edge("retriever", END)
workflow.set_entry_point("router")
app_graph = workflow.compile()

def process_state_graph(query: str) -> str:
    """Invokes the LangGraph orchestrator and returns the final retrieved context strings."""
    initial_state = {"query": query, "query_type": None, "context": None, "error": None}
    final_state = app_graph.invoke(initial_state)
    return final_state.get("context", "")
