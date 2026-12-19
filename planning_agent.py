


from langchain_ollama import ChatOllama
from rag_chatbot import process_question


# 1. Initialize LLM
llm = ChatOllama(
    model="qwen3:1.7b",
    temperature=0
)


# 2. Create a Plan
def create_plan(question):

    prompt = f"""
    You are an academic research planning agent.

    Break the question into 2 or 3 small search questions.
    Each step must help find information from lecture documents.

    Do not answer the question.
    Return only numbered search questions.

    Original Question:
    {question}

    Plan:
    """

    response = llm.invoke(prompt)

    return response.content


# 3. Execute the Plan using the shared RAG system
def execute_plan(plan):

    steps = plan.strip().split("\n")

    results = []
    all_docs = []

    for step in steps:

        step = step.strip()

        if not step:
            continue

        # Remove numbering such as 1. or 2.
        if step[0].isdigit():
            step = step.lstrip("0123456789").lstrip(".)- ")

        if not step:
            continue

        print("\nExecuting:", step)

        # Empty history prevents planning steps from
        # being added to the user's conversation memory.
        answer, search_query, docs = process_question(step, [])

        results.append(answer)
        all_docs.extend(docs)

    return results, all_docs


# 4. Synthesize Final Answer
def synthesize_answer(question, docs):

    context_parts = []

    for doc in docs:

        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "Unknown")

        context_parts.append(
            f"Source: {source}\n"
            f"Page: {page}\n"
            f"Content: {doc.page_content}"
        )

    context = "\n\n".join(context_parts)

    if not context:
        return "The requested information was not found in the lecture documents."

    prompt = f"""
    You are an academic assistant.

    Answer the original question using ONLY
    the retrieved lecture content below.

    Do not add outside knowledge.
    If information is missing, say it is not mentioned.
    Avoid repeating information.

    Original Question:
    {question}

    Retrieved Context:
    {context}

    Final Answer:
    """

    response = llm.invoke(prompt)

    return response.content


# 5. Run Planning Agent
def run_planning_agent(question):

    print("\nCreating plan...")

    plan = create_plan(question)

    print("\nGenerated Plan:")
    print(plan)

    print("\nExecuting the plan...")

    results, docs = execute_plan(plan)

    print("\nGenerating final answer...")

    final_answer = synthesize_answer(question, docs)

    return final_answer, plan, docs


# 6. Run from Terminal
if __name__ == "__main__":

    question = input("\nEnter your question: ")

    answer, plan, docs = run_planning_agent(question)

    print("\nFinal Answer:")
    print(answer)
