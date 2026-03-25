from app.utils.helpers import GraphState
from app.models.ollama import get_llm
from app.rag.prompt import qa_prompt

response_llm = get_llm("mistral")
qa_chain = qa_prompt | response_llm

def response_node(state: GraphState) -> GraphState:
    """Applies guardrails and generates response."""
    print("---RESPONSE AGENT---")
    
    if state.get("error"):
        return state
        
    query = state.get("query", "")
    context = state.get("context", "")
    top_score = state.get("top_score", 0.0)

    # Fast conversational bypass
    if query:
        q_clean = query.lower().replace("?", "").strip()
        greetings = ["hi", "hello", "hey", "how are you", "hello how are you", "is it working", "does it look like its working", "are you working"]
        if any(g in q_clean for g in greetings):
            state["response"] = "Hello! I am your Antino AI Assistant. I am working perfectly and ready to help you!"
            return state
    
    # Check guardrails: empty context or very low similarity
    if not context.strip() or top_score < 0.2:
        context = ""
        
    try:
        result = qa_chain.invoke({
            "retrieved_context": context,
            "query": query
        })
        state["response"] = result
    except Exception as e:
        print(f"Response generation error: {e}")
        state["response"] = "I don't have that information."
        
    return state
