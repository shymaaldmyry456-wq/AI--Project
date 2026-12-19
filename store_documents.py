

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

# 1. Load PDF
file_path = "C:/Users/SoftLaptop/Downloads/selected_topics_materials/Selected-SWE-1_26-27_Lec04.pptx.pdf"

loader = PyPDFLoader(file_path)
pages = loader.load()

# 2. Split documents
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(pages)

print("Total chunks:", len(chunks))

# 3. Connect to Embedding Model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# 4. Create ChromaDB Vector Store
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="software_engineering",
    persist_directory="./chroma_db"
)

print("Documents stored successfully in ChromaDB!")
print("Total stored chunks:", vector_store._collection.count())
