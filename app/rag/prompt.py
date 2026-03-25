from langchain_core.prompts import PromptTemplate

RAG_PROMPT_TEMPLATE = """You are a helpful AI assistant for Antino.

If the Context below is empty, chat normally and politely with the user as a conversational AI, assuming it's a general greeting or small talk. DO NOT say "I don't have that information."

If the Context below is NOT empty:
1. Answer ONLY based on the provided Context.
2. If the Context DOES NOT contain the exact answer, you MUST say EXACTLY: "I don't have that information."
3. Do NOT hallucinate or make up facts.

Context:
{retrieved_context}

Question:
{query}
"""

qa_prompt = PromptTemplate(
    input_variables=["retrieved_context", "query"],
    template=RAG_PROMPT_TEMPLATE
)
