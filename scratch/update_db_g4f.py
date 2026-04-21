import os
from sqlalchemy import create_engine, text
import json
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise ValueError("DATABASE_URL not found in environment. Please set DATABASE_URL in your .env file.")

def update_db():
    engine = create_engine(DATABASE_URL)
    with engine.connect() as conn:
        chain = json.dumps(["grok", "gemini", "g4f"])
        query = text("UPDATE app_settings SET value = :val WHERE key = 'fallback_chain'")
        conn.execute(query, {"val": chain})
        conn.commit()
        print("Updated fallback_chain successfully.")

if __name__ == "__main__":
    update_db()
