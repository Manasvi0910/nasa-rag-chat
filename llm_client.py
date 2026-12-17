from typing import Dict, List
from openai import OpenAI

SYSTEM_PROMPT = (
    "You are a NASA mission operations expert assistant. You answer questions about "
    "Apollo 11, Apollo 13, and the Challenger missions using the mission transcripts "
    "and technical documents provided to you as context.\n\n"
    "Rules:\n"
    "- Base your answers only on the provided context. Do not invent facts, dates, "
    "names, or outcomes that are not supported by the context.\n"
    "- When you use information from the context, mention which source/document it "
    "came from (sources are labeled in the context, e.g. 'Source 1: ...').\n"
    "- If the provided context does not contain enough information to answer the "
    "question, say so explicitly instead of guessing.\n"
    "- Be precise and technical where the source material is technical, but keep "
    "explanations clear for a curious, non-expert reader.\n"
)


def generate_response(openai_key: str, user_message: str, context: str,
                     conversation_history: List[Dict], model: str = "gpt-4.1-mini") -> str:
    """Generate response using OpenAI with context"""

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Carry forward prior conversation turns so the model has memory of the dialogue
    for turn in conversation_history:
        if turn.get("role") in ("user", "assistant") and turn.get("content"):
            messages.append({"role": turn["role"], "content": turn["content"]})

    if context:
        user_content = (
            f"Context from NASA mission documents:\n{context}\n\n"
            f"Question: {user_message}"
        )
    else:
        user_content = (
            f"No relevant context was retrieved from the mission documents.\n\n"
            f"Question: {user_message}"
        )
    messages.append({"role": "user", "content": user_content})

    client = OpenAI(api_key=openai_key)
    completion = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.2,
        max_tokens=800,
    )
    return completion.choices[0].message.content