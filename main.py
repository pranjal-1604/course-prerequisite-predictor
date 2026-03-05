from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()  # loads GROQ_API_KEY

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.3,
)

response = llm.invoke("Explain what an AI agent is in one paragraph.")
print(response.content)