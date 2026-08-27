"""
HANDS-ON STEP 4 OF 5 — Augment the Prompt & Generate an Answer
(matches the slide of the same name)

THE ONE CHANGE FROM THE SLIDE: the slide calls OpenAI's hosted
gpt-4o-mini. Here we point the *same* `openai` Python client at a
local Ollama server instead (Ollama exposes an OpenAI-compatible
endpoint), so nothing leaves your machine and no API key/cost is
needed. Everything else -- prompt shape, retriever, chunking,
embeddings -- is identical to what's on the slide, so what you present
and what you demo will match exactly.

Prereqs (see README.md): `ollama serve` running, and a model pulled,
e.g. `ollama pull llama3.1`.
"""
from openai import OpenAI

from step3_retrieve import query, results

client = OpenAI(
    base_url="http://localhost:11434/v1",  # Ollama's OpenAI-compatible API
    api_key="ollama",  # required by the client library; Ollama ignores it
)

LOCAL_MODEL = "llama3.1"  # any model you've pulled with `ollama pull`


def build_prompt(context: str, question: str) -> str:
    return f"""Answer using ONLY the context below.
If the answer isn't in the context, say you don't know.

Context:
{context}

Question: {question}
Answer:"""


context = "\n\n".join(r.page_content for r in results)
prompt = build_prompt(context, query)

response = client.chat.completions.create(
    model=LOCAL_MODEL,
    messages=[{"role": "user", "content": prompt}],
    temperature=0,
)

print(response.choices[0].message.content)
