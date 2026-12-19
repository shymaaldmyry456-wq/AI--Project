

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma

# 1. Connect to the LLM
llm = ChatOllama(
    model="qwen3:1.7b",
    temperature=0
)

# 2. Connect to Embedding Model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# 3. Connect to ChromaDB
vector_store = Chroma(
    collection_name="software_engineering",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

# 4. Ask a question
question = "What is REST?"

docs = vector_store.similarity_search(
    question,
    k=5
)

# Remove documents with very little content
docs = [
    doc for doc in docs
    if len(doc.page_content.strip()) > 100
]

# 6. Combine retrieved content
context = "\n\n".join(
    doc.page_content for doc in docs
)


# 7. Create prompt


prompt = f"""
You are an academic assistant answering questions from lecture notes.

IMPORTANT:
- Use ONLY facts explicitly stated in the context.
- Never add definitions from your own knowledge.
- Do not assume that a common REST principle is mentioned in the documents.
- If the context does not define a term directly, clearly say so.
- Distinguish between information explicitly stated and information not provided.
- Do not repeat the same information.
- Give a short and clear answer.

Context:
{context}

Question:
{question}

Answer:
"""


# 8. Generate answer
response = llm.invoke(prompt)

print("\nQuestion:", question)
print("\nAI Answer:")
print(response.content)
