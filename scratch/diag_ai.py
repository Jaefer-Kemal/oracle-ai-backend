import os
import sys

# Add the parent directory to sys.path so we can import 'core'
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session
from core.providers.factory import ProviderFactory
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise ValueError("DATABASE_URL not found in environment. Please set DATABASE_URL in your .env file.")

def test_providers():
    engine = create_engine(DATABASE_URL)
    prompt = "Hi"
    
    with Session(engine) as db:
        print("--- Testing Grok ---")
        try:
            res = ProviderFactory._call_provider(db, "grok", prompt)
            print(f"Grok Result: {res}")
        except Exception as e:
            print(f"Grok Crash: {e}")
            
        print("\n--- Testing Gemini ---")
        try:
            res = ProviderFactory._call_provider(db, "gemini", prompt)
            print(f"Gemini Result: {res}")
        except Exception as e:
            print(f"Gemini Crash: {e}")

if __name__ == "__main__":
    test_providers()
