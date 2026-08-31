"""
backend/core/agent.py
LangGraph-based agentic RAG loop with multi-provider LLM support.

Graph topology:
  retrieve_node --> grade_node --> generate_node (sufficient or max iterations)
                              --> clarify_node  (clarification_needed)
                              --> rewrite_node  (insufficient + iterations < 3)
                                      |
                                      v
                              retrieve_node (loop)

All LLM calls are handled by the ``call_llm`` helper which transparently
supports Anthropic, OpenAI, and Ollama.
"""

from __future__ import annotations

import json
import logging
from typing import Any, TypedDict

logger = logging.getLogger(__name__)

# ── Agent State ────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    query: str
    original_query: str
    conversation_history: list[dict]
    retrieved_chunks: list[dict]
    answer: str
    sources: list[dict]
    confidence: str          # "high" | "medium" | "low"
    iterations: int
    needs_clarification: bool
    clarification_question: str
    final: bool
    error: str
    knowledge_domain: str    # "payments" | "wealth" | "" (no filter)


# ── LLM Abstraction ────────────────────────────────────────────────────────────

def call_llm(
    messages: list[dict],
    system: str | None = None,
    temperature: float = 0.1,
) -> str:
    """
    Unified LLM call that works with Anthropic, OpenAI, and Ollama.

    Parameters
    ----------
    messages : list[dict]
        Conversation messages: [{"role": "user"|"assistant", "content": str}, ...]
    system : str | None
        Optional system prompt.
    temperature : float
        Sampling temperature.

    Returns
    -------
    str
        The model's text response.
    """
    from backend.config import get_settings
    from backend.utils.exceptions import LLMAPIError, LLMAuthError

    settings = get_settings()
    provider = settings.llm_provider.lower()

    try:
        if provider == "anthropic":
            return _call_anthropic(settings, messages, system, temperature)
        elif provider == "openai":
            return _call_openai(settings, messages, system, temperature)
        elif provider == "ollama":
            return _call_ollama(settings, messages, system, temperature)
        else:
            raise LLMAPIError(
                f"Unknown LLM provider: {provider}",
                user_message="LLM provider is not configured correctly.",
            )

    except (LLMAPIError, LLMAuthError):
        raise
    except Exception as exc:
        from backend.utils.exceptions import classify_exception
        raise classify_exception(exc) from exc


def _call_anthropic(settings, messages: list[dict], system: str | None, temperature: float) -> str:
    import anthropic

    client = settings.get_llm_client()
    kwargs: dict[str, Any] = {
        "model": settings.anthropic_model,
        "max_tokens": 2048,
        "temperature": temperature,
        "messages": messages,
    }
    if system:
        kwargs["system"] = system

    response = client.messages.create(**kwargs)
    return response.content[0].text


def _call_openai(settings, messages: list[dict], system: str | None, temperature: float) -> str:
    client = settings.get_llm_client()

    full_messages = []
    if system:
        full_messages.append({"role": "system", "content": system})
    full_messages.extend(messages)

    response = client.chat.completions.create(
        model=settings.openai_model,
        messages=full_messages,
        temperature=temperature,
        max_tokens=2048,
    )
    return response.choices[0].message.content or ""


def _call_ollama(settings, messages: list[dict], system: str | None, temperature: float) -> str:
    import httpx

    client: httpx.Client = settings.get_llm_client()

    full_messages = []
    if system:
        full_messages.append({"role": "system", "content": system})
    full_messages.extend(messages)

    payload = {
        "model": settings.ollama_model,
        "messages": full_messages,
        "stream": False,
        "options": {"temperature": temperature},
    }

    response = client.post("/api/chat", json=payload)
    response.raise_for_status()
    data = response.json()
    return data.get("message", {}).get("content", "")


# ── Graph Nodes ────────────────────────────────────────────────────────────────

def retrieve_node(state: AgentState) -> AgentState:
    """Embed the current query and retrieve relevant chunks."""
    from backend.core.retriever import get_retriever
    from backend.utils.exceptions import NoResultsError

    try:
        retriever = get_retriever()
        chunks = retriever.retrieve(
            query=state["query"],
            top_k=5,
            knowledge_domain=state.get("knowledge_domain") or None,
        )
        return {**state, "retrieved_chunks": chunks, "error": ""}

    except NoResultsError as exc:
        logger.warning("Retrieval returned no results: %s", exc)
        return {**state, "retrieved_chunks": [], "error": str(exc)}

    except Exception as exc:
        logger.error("Retrieval node error: %s", exc, exc_info=True)
        return {**state, "retrieved_chunks": [], "error": str(exc)}


def grade_node(state: AgentState) -> AgentState:
    """
    Ask the LLM whether the retrieved documents are sufficient to answer
    the query.  Sets the routing outcome in state.
    """
    query = state["query"]
    chunks = state["retrieved_chunks"]
    error = state.get("error", "")

    # If retrieval completely failed, route to generate with best-effort
    if not chunks:
        return {
            **state,
            "_grade": "insufficient",
        }

    context_preview = "\n\n".join(
        f"[Doc {i+1}]: {c['text'][:300]}" for i, c in enumerate(chunks[:5])
    )

    system = (
        "You are a relevance grader. Evaluate whether the retrieved documents "
        "are sufficient to answer the user's question.\n"
        "Respond with EXACTLY one of these JSON objects:\n"
        '{"grade": "sufficient"}   - documents clearly answer the question\n'
        '{"grade": "insufficient"} - documents do not address the question\n'
        '{"grade": "clarification_needed"} - question is ambiguous or too vague\n'
        "Respond with only the JSON object, no other text."
    )

    messages = [
        {
            "role": "user",
            "content": (
                f"Question: {query}\n\n"
                f"Retrieved documents:\n{context_preview}\n\n"
                "Are these documents sufficient to answer the question?"
            ),
        }
    ]

    try:
        response = call_llm(messages, system=system, temperature=0.0)
        response = response.strip()
        # Extract JSON even if wrapped in markdown code fences
        if "```" in response:
            import re
            match = re.search(r"\{[^}]+\}", response)
            response = match.group(0) if match else response
        grade_data = json.loads(response)
        grade = grade_data.get("grade", "insufficient")
    except Exception as exc:
        logger.warning("Grade parsing failed (%s), defaulting to 'insufficient'", exc)
        grade = "insufficient"

    return {**state, "_grade": grade}


def rewrite_node(state: AgentState) -> AgentState:
    """Rewrite the query to improve retrieval results."""
    original_query = state["original_query"]
    current_query = state["query"]
    iterations = state.get("iterations", 0)

    system = (
        "You are a query rewriting assistant. "
        "Rewrite the given query to improve document retrieval. "
        "Make it more specific, add synonyms, or rephrase the intent. "
        "Respond with ONLY the rewritten query string, no explanation."
    )

    messages = [
        {
            "role": "user",
            "content": (
                f"Original query: {original_query}\n"
                f"Current query: {current_query}\n"
                f"Attempt: {iterations + 1}\n\n"
                "Please rewrite the query to find better matching documents."
            ),
        }
    ]

    try:
        rewritten = call_llm(messages, system=system, temperature=0.3)
        rewritten = rewritten.strip().strip('"').strip("'")
    except Exception as exc:
        logger.warning("Query rewriting failed: %s", exc)
        rewritten = current_query  # Fall back to original

    logger.info("Query rewritten: %r -> %r", current_query, rewritten)
    return {**state, "query": rewritten, "iterations": iterations + 1}


def clarify_node(state: AgentState) -> AgentState:
    """Generate a clarifying question for the user."""
    query = state["query"]

    system = (
        "You are a helpful assistant. The user's query is ambiguous. "
        "Generate a single, clear clarifying question that will help you "
        "understand what they need. Be concise and direct."
    )

    messages = [
        {
            "role": "user",
            "content": f"The user asked: {query!r}\n\nWhat clarifying question should I ask?",
        }
    ]

    try:
        clarification = call_llm(messages, system=system, temperature=0.3)
        clarification = clarification.strip()
    except Exception as exc:
        logger.warning("Clarification generation failed: %s", exc)
        clarification = "Could you please provide more details about your question?"

    return {
        **state,
        "needs_clarification": True,
        "clarification_question": clarification,
        "final": True,
    }


def generate_node(state: AgentState) -> AgentState:
    """
    Generate the final answer using the retrieved context and conversation history.
    Includes source citations in [1], [2] format.
    """
    query = state["query"]
    original_query = state["original_query"]
    chunks = state["retrieved_chunks"]
    conversation_history = state.get("conversation_history", [])

    # Build context with numbered citations
    if chunks:
        context_parts = []
        for i, chunk in enumerate(chunks, start=1):
            source = chunk.get("metadata", {}).get("source_file", "unknown")
            page = chunk.get("metadata", {}).get("page_number", "")
            page_str = f", page {page}" if page else ""
            context_parts.append(
                f"[{i}] Source: {source}{page_str}\n{chunk['text']}"
            )
        context = "\n\n---\n\n".join(context_parts)
    else:
        context = "No relevant documents were retrieved."

    system = """You are a helpful, accurate RAG assistant. Answer the user's question
based ONLY on the provided context documents. Follow these rules:

1. CITATIONS: You MUST cite sources using [1], [2], etc. inline in your answer
   whenever you use information from the documents. For example:
   "According to the documentation [1], the process involves..."

2. ACCURACY: Only state what is explicitly supported by the context.
   If the context is insufficient, say so clearly.

3. FORMAT: Use clear, well-structured prose. Use bullet points or numbered
   lists when appropriate.

4. HONESTY: If you cannot find the answer in the context, say:
   "I don't have enough information in the provided documents to answer this."

5. CONFIDENCE: End your response with one line:
   Confidence: high | medium | low
   (high = context directly answers the question,
    medium = partial or indirect answer,
    low = answer inferred or context insufficient)"""

    # Build conversation context
    history_messages = []
    for msg in conversation_history[-6:]:  # Include last 3 exchanges
        if msg.get("role") and msg.get("content"):
            history_messages.append({"role": msg["role"], "content": msg["content"]})

    user_message = (
        f"Context documents:\n\n{context}\n\n"
        f"Question: {original_query}"
    )
    if query != original_query:
        user_message += f"\n(Searched using: {query!r})"

    history_messages.append({"role": "user", "content": user_message})

    try:
        answer_raw = call_llm(history_messages, system=system, temperature=0.1)
        answer_raw = answer_raw.strip()

        # Parse out confidence level
        confidence = "medium"
        lines = answer_raw.splitlines()
        answer_lines = []
        for line in lines:
            lower = line.lower().strip()
            if lower.startswith("confidence:"):
                conf_val = lower.replace("confidence:", "").strip()
                if conf_val in ("high", "medium", "low"):
                    confidence = conf_val
            else:
                answer_lines.append(line)

        answer = "\n".join(answer_lines).strip()

    except Exception as exc:
        logger.error("Generate node LLM call failed: %s", exc, exc_info=True)
        from backend.utils.exceptions import classify_exception
        rag_exc = classify_exception(exc)
        return {
            **state,
            "answer": rag_exc.user_message,
            "sources": [],
            "confidence": "low",
            "final": True,
            "error": str(exc),
        }

    # Build sources list for the response
    sources = []
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk.get("metadata", {})
        sources.append({
            "index": i,
            "text": chunk["text"][:400],  # Preview
            "source_file": meta.get("source_file", ""),
            "page_number": meta.get("page_number"),
            "section": meta.get("section"),
            "rerank_score": chunk.get("rerank_score", 0.0),
            "distance": chunk.get("distance", 0.0),
        })

    return {
        **state,
        "answer": answer,
        "sources": sources,
        "confidence": confidence,
        "needs_clarification": False,
        "final": True,
        "error": "",
    }


def error_node(state: AgentState) -> AgentState:
    """Handle errors gracefully."""
    error_msg = state.get("error", "An unknown error occurred.")
    logger.error("Agent error node triggered: %s", error_msg)

    return {
        **state,
        "answer": (
            "I encountered an error while processing your request. "
            f"Details: {error_msg}"
        ),
        "sources": [],
        "confidence": "low",
        "final": True,
    }


# ── Routing logic ──────────────────────────────────────────────────────────────

def _route_after_grade(state: AgentState) -> str:
    """Determine the next node based on the grading result."""
    grade = state.get("_grade", "insufficient")
    iterations = state.get("iterations", 0)

    if grade == "sufficient":
        return "generate"
    elif grade == "clarification_needed":
        return "clarify"
    else:  # insufficient
        if iterations < 1:
            return "rewrite"
        else:
            return "generate"  # Best-effort after max iterations


# ── Graph Builder ──────────────────────────────────────────────────────────────

def build_graph():
    """Build and compile the LangGraph StateGraph."""
    from langgraph.graph import END, StateGraph

    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade", grade_node)
    graph.add_node("rewrite", rewrite_node)
    graph.add_node("clarify", clarify_node)
    graph.add_node("generate", generate_node)
    # Entry point
    graph.set_entry_point("retrieve")

    # Edges
    graph.add_edge("retrieve", "grade")

    graph.add_conditional_edges(
        "grade",
        _route_after_grade,
        {
            "generate": "generate",
            "clarify": "clarify",
            "rewrite": "rewrite",
        },
    )

    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("generate", END)
    graph.add_edge("clarify", END)

    return graph.compile()


# Module-level compiled graph (lazy)
_compiled_graph = None


def get_graph():
    """Return the compiled LangGraph, building it on first call."""
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


# ── Public API ─────────────────────────────────────────────────────────────────

def run(query: str, conversation_history: list[dict], knowledge_domain: str = "") -> dict:
    """
    Execute the agentic RAG loop.

    Parameters
    ----------
    query : str
        The user's question.
    conversation_history : list[dict]
        Previous turns: [{"role": "user"|"assistant", "content": str}, ...]

    Returns
    -------
    dict
        Final AgentState dict with keys:
        answer, sources, confidence, needs_clarification,
        clarification_question, query (possibly rewritten), original_query, error.
    """
    graph = get_graph()

    initial_state: AgentState = {
        "query": query,
        "original_query": query,
        "conversation_history": conversation_history or [],
        "retrieved_chunks": [],
        "answer": "",
        "sources": [],
        "confidence": "medium",
        "iterations": 0,
        "needs_clarification": False,
        "clarification_question": "",
        "final": False,
        "error": "",
        "knowledge_domain": knowledge_domain or "",
    }

    try:
        final_state = graph.invoke(initial_state)
        return final_state
    except Exception as exc:
        logger.error("Agent graph invocation failed: %s", exc, exc_info=True)
        return {
            **initial_state,
            "answer": "An unexpected error occurred. Please try again.",
            "error": str(exc),
            "final": True,
        }
