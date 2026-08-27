"""
HANDS-ON STEP 5 OF 5 — Wire It All Into One Reusable Function
(matches the slide of the same name)
"""
from openai import OpenAI

from step2_embed_and_index import vectorstore
from step4_generate import build_prompt, LOCAL_MODEL

retriever = vectorstore.as_retriever(
    search_type="similarity", search_kwargs={"k": 4}
)

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")


def rag_answer(question: str, k: int = 4) -> str:
    docs = retriever.invoke(question)
    context = "\n\n".join(d.page_content for d in docs)
    prompt = build_prompt(context, question)  # from Step 4
    reply = client.chat.completions.create(
        model=LOCAL_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return reply.choices[0].message.content


if __name__ == "__main__":
    # Try it live -- type your own questions during the session.
    # Press Enter on an empty line, or type 'quit', to stop.
    print("Ask questions about the syllabus (Enter blank or 'quit' to stop).\n")
    while True:
        try:
            question = input("Question: ").strip()
        except EOFError:
            break
        if not question or question.lower() in {"quit", "exit"}:
            break
        print(rag_answer(question), "\n")
