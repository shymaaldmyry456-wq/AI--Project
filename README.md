# 🤖 AI Lecture Assistant

## 📌 About The Project

AI Lecture Assistant is an AI-powered application designed to help students understand and study their lecture materials.

Users can upload PDF lecture files and ask questions about their content. The assistant retrieves relevant information from the uploaded documents and generates answers based on the lecture content.

## ✨ Features

- Upload PDF lecture files.
- Ask questions about lecture content.
- Retrieval-Augmented Generation (RAG).
- Retrieve relevant information from uploaded documents.
- Display answer sources and page numbers.
- Multiple AI Agents:
  - Tool Calling Agent
  - Planning Agent
  - Routing Agent
- Interactive chat interface.

## 🛠️ Technologies Used

- Python
- Streamlit
- LangChain
- ChromaDB
- Ollama
- Qwen3
- Nomic Embeddings

## ⚙️ How It Works

1. Upload a lecture PDF.
2. Extract and split the document text into chunks.
3. Generate embeddings for the text.
4. Store embeddings in ChromaDB.
5. Retrieve relevant chunks based on the user's question.
6. Generate an answer using the retrieved context.
7. Display the answer with its source information.

## 📸 Screenshots

### 1. Main Interface
![Main Interface](Screenshot (29))

### 2. AI Generated Answer
![AI Response]( Screenshot (30))
)

### 3. AI Agents Selection
![AI Agents]( Screenshot (31))
)

## 🚀 Installation & Usage

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## 🎯 Project Goal

To provide students with an intelligent study assistant that makes understanding lecture materials easier through AI-powered document retrieval and question answering.

