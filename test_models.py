

from langchain_ollama import ChatOllama, OllamaEmbeddings

# 1. Connect to the LLM
llm = ChatOllama(
    model="qwen3:1.7b",
    temperature=0
)

# 2. Test text generation
response = llm.invoke("What is RAG in artificial intelligence?")

print("LLM Response:")
print(response.content)

# 3. Connect to the Embedding Model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# 4. Test embeddings
vector = embeddings.embed_query("Artificial Intelligence and RAG")

print("\nEmbedding Test:")
print("Vector length:", len(vector))
print("First 5 values:", vector[:5])

print("\nBoth models are working successfully!")
