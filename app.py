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

resp2 = llm.invoke("What are the main risks in this system?")
print("-----------------------------------")
print("Response 2: ", resp2.content)
print("-----------------------------------")    

messages = [
    SystemMessage(content="You are a senior AI architect reviewing production systems."),
    HumanMessage(content="We are building an AI system for processing medical insurance claims."),
    HumanMessage(content="What are the main risks in this system?")
]

resp3 = llm.invoke(messages)
print("-----------------------------------")
print("Response 3: ", resp3.content)
print("-----------------------------------")
