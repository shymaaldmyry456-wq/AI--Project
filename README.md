

# AI Lecture Assistant

## 1. Project Overview

AI Lecture Assistant is an AI-powered application that helps students understand and search their Software Engineering lecture documents.

The application uses Retrieval-Augmented Generation (RAG), LangChain, Ollama, and multiple AI agent patterns to provide answers based on uploaded lecture PDFs.

## 2. Main Features

- Upload PDF lecture documents.
- Extract and split PDF content into smaller chunks.
- Generate embeddings using Ollama.
- Store document embeddings in ChromaDB.
- Retrieve relevant lecture content based on user questions.
- Generate answers using a local Large Language Model.
- Prevent uploading duplicate PDF documents.
- Maintain conversation history.

## 3. AI Agent Patterns

### 3.1 Tool Calling Agent

Uses tools to perform specific tasks:
- Search lecture documents.
- Perform mathematical calculations.

### 3.2 Planning Agent

Performs multi-step research:
1. Creates a search plan.
2. Executes each search step.
3. Combines retrieved information.
4. Generates a final answer.

### 3.3 Routing Agent

Classifies user questions into three categories:

- RAG: Academic and lecture-related questions.
- GENERAL: Greetings and general conversation.
- OTHER: Questions outside the project scope.

### 3.4 Reflection

A reflection prototype is included to review generated answers against retrieved context.

## 4. Technologies Used

- Python 3.12
- LangChain
- Ollama
- Qwen3 1.7B
- Nomic Embed Text
- ChromaDB
- Streamlit
- PyPDF

## 5. Project Structure

```text
AI-Agent-Project/
│
├── documents/
│   └── Lecture PDFs
│
├── chroma_db/
│
├── app.py
├── rag_chatbot.py
├── rag_pipeline.py
├── load_documents.py
├── split_documents.py
├── store_documents.py
├── search_documents.py
├── generate_answer.py
├── agent.py
├── tools_agent.py
├── planning_agent.py
├── reflection.py
├── memory_test.py
├── test_models.py
│
├── requirements.txt
└── README.md
```

## 6. Installation Requirements

### Python

Install Python 3.12.

### Ollama

Install Ollama and download the required models:

```bash
ollama pull qwen3:1.7b
ollama pull nomic-embed-text
```

## 7. Installation

Create and activate a virtual environment:

```bash
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 8. Run the Application

Make sure Ollama is running, then execute:

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal.

## 9. How to Use

1. Open the application.
2. Upload a lecture PDF.
3. Click Process PDF.
4. Choose an AI Agent.
5. Enter your question.
6. Review the generated answer and retrieved sources.

## 10. Data and Answer Grounding

The application retrieves relevant lecture chunks from ChromaDB before generating academic answers.

The RAG-based answer generation process is designed to use retrieved lecture content rather than unsupported external information.
