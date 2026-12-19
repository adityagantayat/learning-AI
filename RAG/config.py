"""Shared Gemini client and model configuration."""

from pathlib import Path
from dotenv import load_dotenv
from google import genai

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DB_DIR = str(BASE_DIR / "db" / "chroma_db")

MODEL = "gemini-3.5-flash-lite"
client = genai.Client()
