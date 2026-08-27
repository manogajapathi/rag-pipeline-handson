"""
HANDS-ON STEP 2 OF 5 — Embed Chunks & Build the Vector Index
(matches the slide of the same name — this step is already 100% local
in the original slides: HuggingFace sentence-transformers + FAISS)
"""
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from step1_load_and_split import chunks

embedder = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = FAISS.from_documents(chunks, embedder)
vectorstore.save_local("faiss_index")  # persist to disk

print("Indexed", vectorstore.index.ntotal, "chunks")

# Runs locally, free, and fast -- great for a workshop. Swap in OpenAI's
# text-embedding-3-small for production quality if you want a hosted
# embedding model instead, but it isn't required here.
