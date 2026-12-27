from pathlib import Path
from dotenv import load_dotenv
import os
from functools import lru_cache
from langchain_groq import ChatGroq


ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


@lru_cache(maxsize=1)
def get_llm():
    return ChatGroq(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        temperature=0,
        timeout=60,
        max_retries=1
    )