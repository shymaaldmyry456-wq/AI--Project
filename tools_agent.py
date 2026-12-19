


import ast
import operator
import re

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import (
    HumanMessage,
    ToolMessage,
    SystemMessage
)

from rag_chatbot import process_question


# 1. Initialize LLM
llm = ChatOllama(
    model="qwen3:1.7b",
    temperature=0
)


# 2. Shared conversation and search results
_active_chat_history = []
_last_search = {
    "search_query": "",
    "docs": []
}


# 3. Search Lecture Tool
@tool
def search_lecture(question: str) -> str:
    """Search uploaded software engineering lectures using RAG."""

    global _last_search

    answer, search_query, docs = process_question(
        question,
        _active_chat_history
    )

    _last_search = {
        "search_query": search_query,
        "docs": docs
    }

    return answer


# 4. Calculator Tool
@tool
def calculate(expression: str) -> str:
    """Calculate a mathematical expression safely."""

    allowed_operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod,
        ast.USub: operator.neg
    }

    def evaluate(node):

        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value

        if isinstance(node, ast.BinOp) and type(node.op) in allowed_operators:
            return allowed_operators[type(node.op)](
                evaluate(node.left),
                evaluate(node.right)
            )

        if isinstance(node, ast.UnaryOp) and type(node.op) in allowed_operators:
            return allowed_operators[type(node.op)](
                evaluate(node.operand)
            )

        raise ValueError("Unsupported expression")

    try:
        tree = ast.parse(expression, mode="eval")
        result = evaluate(tree.body)
        return str(result)

    except Exception:
        return "Invalid mathematical expression."


# 5. Register Tools
tools = [
    search_lecture,
    calculate
]

tools_by_name = {
    tool_item.name: tool_item
    for tool_item in tools
}


# 6. Bind Tools to LLM
llm_with_tools = llm.bind_tools(tools)


# 7. Extract Original Mathematical Expression
def extract_expression(question):

    match = re.search(
        r'[-+]?\d+(?:\.\d+)?(?:\s*[\+\-\*/%]\s*[-+]?\d+(?:\.\d+)?|\s*\*\*\s*[-+]?\d+(?:\.\d+)?)*',
        question
    )

    if match:
        return match.group(0)

    return None


# 8. Run Tool Calling Agent
def run_agent(question, chat_history):

    global _active_chat_history, _last_search

    _active_chat_history = chat_history

    _last_search = {
        "search_query": "",
        "docs": []
    }

    messages = [
        SystemMessage(content="""
        You are an academic assistant.

        Rules:
        1. For software engineering, REST, APIs,
           or lecture questions, you MUST call search_lecture.
        2. For mathematical calculations,
           you MUST call calculate.
        3. Never answer academic questions from general knowledge.
        4. For calculate:
           - Copy the exact mathematical expression from the user.
           - Do not add, remove, or change numbers or operators.
           - Pass the original expression directly to calculate.
        """),

        HumanMessage(content=question)
    ]

    for _ in range(5):

        response = llm_with_tools.invoke(messages)

        messages.append(response)

        if not response.tool_calls:

            answer = response.content

            chat_history.append((question, answer))

            return answer, None, "", []

        for tool_call in response.tool_calls:

            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_id = tool_call["id"]

            print("\nSelected Tool:", tool_name)
            print("Tool Arguments:", tool_args)

            selected_tool = tools_by_name.get(tool_name)

            if selected_tool is None:

                result = "Unknown tool."

            else:

                if tool_name == "calculate":

                    original_expression = extract_expression(question)

                    if original_expression is None:
                        result = "No valid mathematical expression found."
                    else:
                        result = calculate.invoke({
                            "expression": original_expression
                        })

                else:

                    result = selected_tool.invoke(tool_args)

            print("Tool Result:", result)

            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=tool_id
                )
            )

            if tool_name == "search_lecture":

                return (
                    str(result),
                    tool_name,
                    _last_search["search_query"],
                    _last_search["docs"]
                )

            if tool_name == "calculate":

                chat_history.append((question, str(result)))

                return str(result), tool_name, "", []

    answer = "Maximum tool execution steps reached."

    chat_history.append((question, answer))

    return answer, None, "", []


# 9. Run Application
if __name__ == "__main__":

    print("\nTool Calling Agent is ready!")

    chat_history = []

    while True:

        question = input("\nYou: ")

        if question.lower().strip() in ["exit", "quit", "bye"]:
            print("Agent: Goodbye!")
            break

        answer, selected_tool, search_query, docs = run_agent(
            question,
            chat_history
        )

        print("\nSelected Tool:", selected_tool)
        print("\nAgent:", answer)

