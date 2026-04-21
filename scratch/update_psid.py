import os
from sqlalchemy import create_engine, text

from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise ValueError("DATABASE_URL not found in environment. Please set DATABASE_URL in your .env file.")

PSID = os.getenv("GEMINI_1PSID") or os.getenv("PSID")
if not PSID:
    raise ValueError("GEMINI_1PSID not found in environment. Please set GEMINI_1PSID in your .env file.")

def update():
    try:
        engine = create_engine(DATABASE_URL)
        with engine.connect() as conn:
            conn.execute(
                text("UPDATE app_settings SET value = :psid WHERE key = 'gemini_1psid'"),
                {"psid": PSID}
            )
            conn.commit()
            print("Successfully updated __Secure-1PSID in the database.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    update()
