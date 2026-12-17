import os
import time
from dotenv import load_dotenv

load_dotenv()

key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
print("API key found:", bool(key))

from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", timeout=30, max_retries=1)

start = time.time()
try:
    reply = llm.invoke("say hi")
    print("REPLY:", reply.content)
except Exception as e:
    print("ERROR:", str(e)[:400])
print("Seconds:", round(time.time() - start, 1))
