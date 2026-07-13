import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DEEPSEEK_MODEL = "deepseek-chat"


def get_client():
    api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY not set — check your .env file")
    return OpenAI(api_key=api_key, base_url="https://api.deepseek.com")