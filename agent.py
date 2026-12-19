

from langchain_ollama import ChatOllama
from rag_chatbot import process_question


# 1. Initialize LLM
llm = ChatOllama(
    model="qwen3:1.7b",
    temperature=0
)


# 2. Routing Function
def classify_question(question):

    prompt = f"""
    Classify the user's question into ONE category:

    RAG: Questions about software engineering,
    REST, APIs, or lecture content.

    GENERAL: Greetings or general conversation.

    OTHER: Unrelated questions.

    Return ONLY one category:
    RAG, GENERAL, or OTHER.

    Question: {question}
    """

    response = llm.invoke(prompt)

    result = response.content.strip().upper()

    if "RAG" in result:
        return "RAG"

    elif "GENERAL" in result:
        return "GENERAL"

    else:
        return "OTHER"


# 3. Handle User Question
def run_agent(question, chat_history=None):

    if chat_history is None:
        chat_history = []

    route = classify_question(question)

    print("\nRouting Decision:", route)

    if route == "RAG":

        print("\nSearching lecture documents...")

        answer, search_query, docs = process_question(
            question,
            chat_history
        )

        return route, answer, search_query, docs

    elif route == "GENERAL":

        response = llm.invoke(
            f"Reply politely to this message: {question}"
        )

        answer = response.content

        chat_history.append((question, answer))

        return route, answer, "", []

    else:

        answer = (
            "Sorry, this question is outside the scope "
            "of this project."
        )

        chat_history.append((question, answer))

        return route, answer, "", []


# 4. Run Agent from Terminal
if __name__ == "__main__":

    print("\nAI Routing Agent is ready!")

    chat_history = []

    while True:

        question = input("\nYou: ")

        if question.lower() in ["exit", "quit", "bye"]:
            print("Agent: Goodbye!")
            break

        route, answer, search_query, docs = run_agent(
            question,
            chat_history
        )

        print("\nRouting Decision:", route)
        print("\nAgent:", answer)

