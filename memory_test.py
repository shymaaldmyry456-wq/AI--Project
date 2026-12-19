

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage

# 1. Connect to the LLM
llm = ChatOllama(
    model="qwen3:1.7b",
    temperature=0
)

# 2. Create conversation history
chat_history = []

# 3. First question
question1 = "What is REST?"

response1 = llm.invoke([
    HumanMessage(content=question1)
])

# Save the first conversation
chat_history.append(HumanMessage(content=question1))
chat_history.append(AIMessage(content=response1.content))

print("Question 1:", question1)
print("Answer 1:", response1.content)

# 4. Second question
question2 = "What are its characteristics?"

response2 = llm.invoke(
    chat_history + [HumanMessage(content=question2)]
)

print("\nQuestion 2:", question2)
print("Answer 2:", response2.content)
