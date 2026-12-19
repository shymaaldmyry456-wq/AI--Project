



import os
import hashlib

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# 1. LLM Configuration
llm = ChatOllama(
    model="qwen3:1.7b",
    temperature=0
)


# 2. Embedding Model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)


# 3. Vector Database
vector_store = Chroma(
    collection_name="software_engineering",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)


# 4. Question Rewriting Prompt
rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", """
    You are a question rewriting assistant.

    Your task:
    - Understand the user's latest question using conversation history.
    - Resolve references such as it, its, they, and them.
    - Preserve the original meaning and intent.
    - Do not add new questions or topics.
    - Return only one standalone question.
    """),

    ("human", """
    Conversation History:
    {history}

    Latest Question:
    {question}
    """)
])

rewrite_chain = rewrite_prompt | llm | StrOutputParser()


# 5. Grounded Answer Prompt
answer_prompt = ChatPromptTemplate.from_messages([
    ("system", """
    You are a strict academic assistant.

    Answer using ONLY the retrieved context.

    Rules:
    1. Every factual claim must have direct evidence.
    2. Include the source page for factual claims.
    3. Never use external or pretrained knowledge.
    4. Never invent missing information.
    5. If information is insufficient, clearly say:
       "The provided lecture context does not contain enough information to answer this question."
    6. A title alone is not evidence for its details.
    7. Do not infer facts that are not explicitly stated.
    """),

    ("human", """
    Retrieved Context:
    {context}

    Question:
    {question}

    Answer using only directly supported evidence.
    """)
])

answer_chain = answer_prompt | llm | StrOutputParser()


# 6. PDF Ingestion
def ingest_pdf(uploaded_file):

    file_bytes = uploaded_file.getvalue()

    file_hash = hashlib.sha256(file_bytes).hexdigest()

    temp_path = f"temp_{file_hash}.pdf"

    try:

        # Check whether this PDF already exists
        existing = vector_store.get(
            where={"file_hash": file_hash},
            limit=1
        )

        if existing["ids"]:
            return "This PDF has already been uploaded."

        # Save PDF temporarily
        with open(temp_path, "wb") as f:
            f.write(file_bytes)

        # Load PDF
        loader = PyPDFLoader(temp_path)
        pages = loader.load()

        if not pages:
            return "No readable pages found in this PDF."

        # Add metadata
        for page in pages:
            page.metadata["source"] = uploaded_file.name
            page.metadata["file_hash"] = file_hash

        # Split documents
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = text_splitter.split_documents(pages)

        if not chunks:
            return "No text content found in this PDF."

        # Add documents to existing ChromaDB
        ids = [
            f"{file_hash}_{i}"
            for i in range(len(chunks))
        ]

        vector_store.add_documents(
            documents=chunks,
            ids=ids
        )

        return (
            f"PDF uploaded successfully! "
            f"{len(pages)} pages and {len(chunks)} chunks added."
        )

    except Exception as e:

        return f"Error processing PDF: {str(e)}"

    finally:

        if os.path.exists(temp_path):
            os.remove(temp_path)


# 7. Process Question
def process_question(question, chat_history):

    # Prepare conversation history
    history_text = "\n".join(
        f"User: {q}\nAssistant: {a}"
        for q, a in chat_history[-4:]
    )

    # Rewrite question
    search_query = rewrite_chain.invoke({
        "history": history_text,
        "question": question
    })

    # Retrieve relevant documents
    docs = vector_store.similarity_search(
        search_query,
        k=5
    )

    if not docs:

        answer = (
            "The provided lecture context does not contain "
            "enough information to answer this question."
        )

        chat_history.append((question, answer))

        return answer, search_query, docs

    # Prepare context
    context_parts = []

    for doc in docs:

        page_number = doc.metadata.get("page")

        if page_number is not None:
            page_number += 1
        else:
            page_number = doc.metadata.get(
                "page_label",
                "Unknown"
            )

        source = doc.metadata.get(
            "source",
            "Unknown document"
        )

        context_parts.append(
            f"Source: {source}\n"
            f"Page {page_number}:\n"
            f"{doc.page_content}"
        )

    context = "\n\n".join(context_parts)

    # Generate answer
    answer = answer_chain.invoke({
        "context": context,
        "question": question
    })

    # Save conversation
    chat_history.append((question, answer))

    return answer, search_query, docs


# 8. Command Line Interface
if __name__ == "__main__":

    chat_history = []

    print("RAG Chatbot is ready!")
    print("Type 'exit' to stop.\n")

    while True:

        question = input("You: ")

        if question.lower().strip() == "exit":

            print("Chatbot stopped.")
            break

        answer, search_query, docs = process_question(
            question,
            chat_history
        )

        print("\nSearch Query:", search_query)

        print("\n========== RETRIEVED CONTEXT ==========")

        for doc in docs:

            print(
                f"\nSource: {doc.metadata.get('source', 'Unknown')}"
            )

            print(
                f"Page: {doc.metadata.get('page', 'Unknown')}"
            )

            print(doc.page_content)

        print("\n=======================================\n")

        print("Assistant:", answer)

        print("\n" + "-" * 50)
