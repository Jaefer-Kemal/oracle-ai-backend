import sys
import os
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.providers.factory import ProviderFactory
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise ValueError("DATABASE_URL not found in environment. Please set DATABASE_URL in your .env file.")

def final_verify():
    engine = create_engine(DATABASE_URL)
    with Session(engine) as db:
        print("Verifying Active Provider from Factory...")
        try:
            import sys
            # This should try the active provider and fallback automatically
            response = ProviderFactory.generate_answer(db, "Hi")
            print(f"Factory Response: {response}".encode(sys.stdout.encoding, errors='replace').decode(sys.stdout.encoding))
        except Exception as e:
            print(f"Factory Failed: {e}")

if __name__ == "__main__":
    final_verify()
