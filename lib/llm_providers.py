from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os

# Load environment variables from .env file
load_dotenv()

"""
Predefined, ready-to-use model clients.
Import these directly in your code wherever you need them.
"""

# OpenAI
model_openai_gpt5_mini = ChatOpenAI(
    # model="gpt-5", 
    model="gpt-4.1", 
    temperature=0,
    openai_api_key=os.getenv("OPENAI_API_KEY")
)

# Ollama (local)
model_ollama_mistral = ChatOllama(model="mistral:latest", temperature=0)

# Groq
# model_groq_mixtral_8x7b = ChatGroq(model="mixtral-8x7b-32768", temperature=0)


