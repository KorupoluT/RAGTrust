
import os
import time
from dotenv import load_dotenv
from google import genai

load_dotenv()

# Retry temporary Gemini server errors.
def generate_with_retry(client, model, prompt, max_attempts=4):
    for attempt in range(max_attempts):
        try:
            return client.models.generate_content(
                model=model,
                contents=prompt
            )

        except Exception as error:
            status = getattr(error, "code", None)
            if status is None:
                status = getattr(error, "status_code", None)

            # Retry only temporary server-side errors.
            if status not in (500, 502, 503, 504):
                raise

            if attempt == max_attempts - 1:
                raise

            wait_time = 2 ** (attempt + 1)
            print(
                f"Gemini temporarily unavailable. "
                f"Retrying in {wait_time} seconds..."
            )
            time.sleep(wait_time)


def get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key or api_key == "your_api_key_here":
        raise RuntimeError(
            "Set GEMINI_API_KEY in your .env file."
        )

    return genai.Client(api_key=api_key)


def get_model_name(model_name=None):
    return model_name or os.getenv(
        "GEMINI_MODEL",
        "gemini-2.5-flash"
    )


def generate_answer(question, retrieved_chunks, model_name=None):
    client = get_gemini_client()
    model = get_model_name(model_name)

    context = "\n\n".join(
        f"[Source: {c['source']}, page: {c.get('page', 'N/A')}]\n{c['text']}"
        for c in retrieved_chunks
    )

    prompt = f"""Answer the question using ONLY the supplied context.
If the context does not contain the answer, say:
"I cannot answer this from the provided documents."
Do not invent facts. Include source filenames in a short Sources section.

CONTEXT:
{context}

QUESTION:
{question}
"""

    response = generate_with_retry(client, model, prompt)

    return response.text or ""


def judge_faithfulness(question, answer, retrieved_chunks, model_name=None):
    """LLM-as-judge. Returns a score and explanation, not ground truth."""

    client = get_gemini_client()
    model = get_model_name(model_name)

    context = "\n\n".join(
        c["text"] for c in retrieved_chunks
    )

    prompt = f"""You are a strict evaluator of answer faithfulness.
Judge only whether the answer's factual claims are supported by the context.
Do not judge whether the context itself is true.

Return exactly:
SCORE: <integer 0-5>
REASON: <one or two sentences>

QUESTION: {question}
ANSWER: {answer}
CONTEXT: {context}
"""

    response = generate_with_retry(client, model, prompt)

    raw = response.text or ""
    score = None
    reason = raw.strip()

    for line in raw.splitlines():
        if line.upper().startswith("SCORE:"):
            try:
                score = max(
                    0,
                    min(5, int(line.split(":", 1)[1].strip().split()[0]))
                )
            except (ValueError, IndexError):
                pass

        elif line.upper().startswith("REASON:"):
            reason = line.split(":", 1)[1].strip()

    return {
        "score": score,
        "reason": reason,
        "raw": raw
    }
