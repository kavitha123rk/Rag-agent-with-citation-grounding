import os

import streamlit as st
from dotenv import load_dotenv
from groq import Groq


load_dotenv()

MODEL_NAME = "openai/gpt-oss-20b"


def get_api_key():

    # Local development: read from .env
    api_key = os.getenv("GROQ_API_KEY")

    # Cloud deployment: read from Streamlit Secrets
    if not api_key:
        try:
            api_key = st.secrets["GROQ_API_KEY"]
        except Exception:
            api_key = None

    return api_key


def generate_answer(question, retrieved_chunks):

    if not retrieved_chunks:
        return (
            "I could not find relevant information "
            "in the uploaded document."
        )

    api_key = get_api_key()

    if not api_key:
        return (
            "Groq API key is missing. "
            "Please configure GROQ_API_KEY."
        )

    context_parts = []

    for chunk in retrieved_chunks:

        page_number = chunk.get("page", "Unknown")
        chunk_text = chunk.get("text", "")

        context_parts.append(
            f"[Page {page_number}]\n{chunk_text}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are CiteWise AI, a document-grounded assistant.

Answer the user's question using ONLY the document context below.

Rules:
1. Do not use outside knowledge.
2. Do not invent facts.
3. Cite factual statements using [Page N].
4. Use only page numbers provided in the context.
5. If the answer is unavailable, say:
   "I could not find this information in the document."
6. Keep the answer clear and concise.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    try:

        client = Groq(
            api_key=api_key
        )

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.1,
            max_completion_tokens=700
        )

        answer = response.choices[0].message.content

        if answer:
            return answer.strip()

        return "The AI model returned an empty answer."

    except Exception as error:

        return (
            "Could not generate an answer using Groq.\n\n"
            f"Error: {error}"
        )