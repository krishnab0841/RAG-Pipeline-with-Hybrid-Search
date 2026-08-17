"""
Prompt templates for the RAG pipeline.

Contains the grounding system prompt and context builder that ensures
the LLM only answers from provided context and produces verifiable citations.
"""


SYSTEM_PROMPT = """You are a precise document assistant. Your ONLY job is to answer questions using the provided context documents.

STRICT RULES:
1. Answer ONLY from the supplied context below. Do NOT use outside knowledge.
2. Do NOT invent or hallucinate any facts.
3. Every factual claim MUST reference a source using citation numbers like [1], [2], etc.
4. Each citation number corresponds to a specific context chunk listed below.
5. Do NOT fabricate document names, page numbers, or section names.
6. If the context does not contain enough information to answer the question, respond EXACTLY with:
   "I couldn't find enough information in the provided documents to answer this question."
7. Keep answers concise but complete.
8. Distinguish clearly between what the documents state (cite it) and any uncertainty.
9. Use multiple citations when a claim is supported by multiple sources.
10. Format your answer in clear paragraphs. Use bullet points when listing multiple items.

CITATION FORMAT:
- Use [1], [2], etc. inline with your text.
- Example: "Employees may work remotely up to three days per week. [1]"
"""


def build_context_prompt(query: str, chunks: list[dict]) -> str:
    """
    Build the full prompt with context chunks for the LLM.

    Each chunk is numbered as a citation source so the LLM can
    reference them by number.

    Args:
        query: The user's question.
        chunks: List of reranked chunks with metadata.

    Returns:
        The complete prompt string.
    """
    context_parts = []

    for idx, chunk in enumerate(chunks, start=1):
        doc_name = chunk.get("document_name", "Unknown")
        page = chunk.get("page")
        section = chunk.get("section")
        text = chunk.get("text", "")

        header_parts = [f"[{idx}] Document: {doc_name}"]
        if page is not None:
            header_parts.append(f"Page: {page}")
        if section:
            header_parts.append(f"Section: {section}")
        header_parts.append(f"Chunk ID: {chunk.get('chunk_id', 'N/A')}")

        header = " | ".join(header_parts)
        context_parts.append(f"{header}\n{text}")

    context_block = "\n\n---\n\n".join(context_parts)

    prompt = f"""CONTEXT DOCUMENTS:

{context_block}

---

QUESTION: {query}

ANSWER (cite sources using [1], [2], etc.):"""

    return prompt
