from app.utils.helpers import GraphState
from app.models.ollama import get_llm
from langchain_core.prompts import PromptTemplate

router_llm = get_llm("mistral")

ROUTER_PROMPT = """Analyze the user's query and classify its intent exclusively into one of three categories:
- "image" (if they are asking about pictures, diagrams, what something looks like)
- "table" (if they are asking about structured data, rows, columns, datasets)
- "text" (for all other general questions)

Provide ONLY the category name. No other text.

Query: {query}
Category:"""

prompt = PromptTemplate(input_variables=["query"], template=ROUTER_PROMPT)
router_chain = prompt | router_llm

def router_node(state: GraphState) -> GraphState:
    """Optimizes query and detects expected modality."""
    print("---ROUTER AGENT---")
    
    if state.get("error"):
        return state
        
    query = state.get("query", "")
    if not query:
        state["error"] = "Empty query from Input Agent."
        return state

    # Fast Rule-based Intent Parsing (Skips 10s LLM execution overhead)
    q_clean = query.lower()
    if any(k in q_clean for k in ["image", "picture", "photo", "look like"]):
        state["query_type"] = "image"
    elif any(k in q_clean for k in ["table", "csv", "excel", "dataset", "data structure"]):
        state["query_type"] = "table"
    else:
        state["query_type"] = "text"
        
    print(f"Detected Query Type: {state['query_type']}")
    return state
