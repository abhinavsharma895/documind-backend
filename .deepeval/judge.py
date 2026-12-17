"""DeepEval judge that runs on Groq. Gemini still writes the answers."""
import os

from deepeval.models import DeepEvalBaseLLM
from openai import AsyncOpenAI, OpenAI

GROQ_URL = "https://api.groq.com/openai/v1"
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "openai/gpt-oss-120b")


class GroqJudge(DeepEvalBaseLLM):
    def __init__(self):
        options = {
            "api_key": os.environ["GROQ_API_KEY"],
            "base_url": GROQ_URL,
            "max_retries": 8,  # the client waits and retries on rate limits (429)
        }
        self.client = OpenAI(**options)
        self.async_client = AsyncOpenAI(**options)

    def _request(self, prompt: str) -> dict:
        return {
            "model": JUDGE_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }

    def load_model(self):
        return self.client

    def generate(self, prompt: str) -> str:
        response = self.client.chat.completions.create(**self._request(prompt))
        return response.choices[0].message.content

    async def a_generate(self, prompt: str) -> str:
        response = await self.async_client.chat.completions.create(**self._request(prompt))
        return response.choices[0].message.content

    def get_model_name(self):
        return f"groq/{JUDGE_MODEL}"
