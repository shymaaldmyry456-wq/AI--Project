

from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

# 1. Connect to the Embedding Model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# 2. Connect to the existing ChromaDB
vector_store = Chroma(
    collection_name="software_engineering",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

# 3. Ask a question
query = "What topics are covered in this lecture?"

# 4. Search for the most relevant chunks
results = vector_store.similarity_search(
    query,
    k=3
)

# 5. Display search results
print("Search Results:")

for i, doc in enumerate(results):
    print(f"\nResult {i + 1}")
    print("Page:", doc.metadata.get("page_label"))
    print("Content:", doc.page_content)
    print("-" * 50)
