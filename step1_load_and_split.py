"""
HANDS-ON STEP 1 OF 5 — Load Documents & Split Into Chunks
(matches the slide of the same name)
"""
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

loader = PyPDFLoader("data/arunai-aiml-syllabus.pdf")
docs = loader.load()  # list of page-level Documents

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,  # keep context across boundaries
)
chunks = splitter.split_documents(docs)

print(f"{len(docs)} pages -> {len(chunks)} chunks")

# Why overlap? Splitting exactly at a boundary can cut a concept in half,
# leaving it unretrievable from either chunk. 100-150 char overlap keeps
# ideas intact.
