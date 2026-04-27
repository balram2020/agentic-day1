from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
import os

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

resp1 = llm.invoke("We are building an AI system for processing medical insurance claims.")
print("-----------------------------------")
print("Response 1: ", resp1.content)
print("-----------------------------------")
# Reflection 1: String invoke has no context — each LLM call is stateless and independent.

# Reflection 1 (cont.): This will fail — LLM has no memory of resp1's context.
resp2 = llm.invoke("What are the main risks in this system?")
print("-----------------------------------")
print("Response 2: ", resp2.content)
print("-----------------------------------")
# Reflection 2: Fails — 'this system' is ambiguous; LLM never saw resp1's question.


messages = [
    SystemMessage(content="You are a senior AI architect reviewing production systems."),
    HumanMessage(content="We are building an AI system for processing medical insurance claims."),
    HumanMessage(content="What are the main risks in this system?")
]

resp3 = llm.invoke(messages)
print("-----------------------------------")
print("Response 3: ", resp3.content)
print("-----------------------------------")
# Reflection 3: Works — full message list passes conversation history in one call, giving LLM full context.
# Reflection 3 (prod): Ignoring message history causes context loss, contradictory outputs, and broken agentic workflows.
