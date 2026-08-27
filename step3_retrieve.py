"""
HANDS-ON STEP 3 OF 5 — Retrieve the Most Relevant Chunks
(matches the slide of the same name)
"""
from step2_embed_and_index import vectorstore

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4},  # top-4 matches
)

DEFAULT_QUERY = "What book do I have to refer to learn DevOps?"


def get_live_query(prompt: str = "\nType a question about the syllabus (Enter for default): ") -> str:
    """Lets you type a question live during the session instead of using
    the hardcoded default. Falls back to the default if run non-interactively
    (e.g. piped input) or if you just press Enter."""
    try:
        typed = input(prompt).strip()
    except EOFError:
        typed = ""
    return typed or DEFAULT_QUERY


query = get_live_query()
results = retriever.invoke(query)

for r in results:
    print(r.metadata["page"], "->", r.page_content[:80])

# Choosing k: too small and you miss relevant context; too large and you
# dilute the prompt with noise and waste tokens. k = 3-6 is a common
# starting point -- tune it on your own dataset.
