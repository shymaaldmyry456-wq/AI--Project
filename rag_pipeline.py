


from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma


# 1. Initialize Models
llm = ChatOllama(
    model="qwen3:1.7b",
    temperature=0
)

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)


# 2. Prepare Vector Database
def create_vector_store():

    file_path = "documents/Selected-SWE-1_26-27_Lec04.pptx.pdf"

    loader = PyPDFLoader(file_path)
    pages = loader.load()

    print("PDF loaded successfully!")
    print("Total pages:", len(pages))

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(pages)

    print("Total chunks:", len(chunks))

    vector_store = Chroma(
        collection_name="software_engineering",
        embedding_function=embeddings,
        persist_directory="./chroma_db"
    )

    # Rebuild collection to avoid duplicate documents
    vector_store.delete_collection()

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="software_engineering",
        persist_directory="./chroma_db"
    )

    print("Vector database is ready!")

    return vector_store


# 3. Generate Answer
def ask_question(question, vector_store):

    docs = vector_store.similarity_search(
        question,
        k=5
    )

    docs = [
        doc for doc in docs
        if len(doc.page_content.strip()) > 100
    ]

    if not docs:
        return "No relevant information found in the documents."

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    prompt = f"""
    You are an academic assistant.

    Answer using ONLY facts explicitly stated in the context.
    Do not add information from your general knowledge.
    If information is missing, say it is not mentioned.
    Do not repeat information.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    response = llm.invoke(prompt)

    return response.content


# 4. Run only when this file is executed directly
if __name__ == "__main__":

    vector_store = create_vector_store()

    question = input("Enter your question: ")

    answer = ask_question(question, vector_store)

    print("\nAI Answer:")
    print(answer)
