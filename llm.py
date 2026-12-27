import os

from dotenv import load_dotenv
from groq import Groq as GroqClient
from llama_index.core import Settings
from llama_index.llms.groq import Groq

from rag.config import get_settings

load_dotenv()


def setup_llm():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found in .env file!")

    settings = get_settings()
    llm = Groq(
        model=settings.llm_model,
        api_key=api_key,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
    )
    Settings.llm = llm
    return llm


if __name__ == "__main__":
    # Direct Groq API test (bypasses llama-index)
    load_dotenv()
    settings = get_settings()
    api_key = os.getenv("GROQ_API_KEY")
    client = GroqClient(api_key=api_key)
    response = client.chat.completions.create(
        model=settings.llm_model,
        messages=[{"role": "user", "content": "What is RAG in AI? Answer in 2 sentences."}],
    )
    print("LLM Test:", response.choices[0].message.content)
