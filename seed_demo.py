"""Load the sample company documents and sample conversations for the public demo.

Run once after the database is set up (locally or from the Render shell):

    python seed_demo.py

It is safe to run again: documents that already exist are skipped, and sample
conversations are replaced.
"""
import logging
import pathlib
import uuid
from datetime import datetime, timedelta

from models import ChatHistory, ChatSession, Document, SessionLocal, init_db
from services import CohereService, ParserService

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("seed")

DATA_DIR = pathlib.Path(__file__).parent / "demo_data"

CATEGORIES = {
    "company-overview.md": "Company",
    "delivery.md": "Delivery",
    "price-list-2026.pdf": "Payment",
    "returns-warranty.md": "Returns",
    "showroom-hours.txt": "Locations",
}

SAMPLE_CONVERSATIONS = [
    [
        ("How long does delivery to Hawassa take?",
         "Delivery to other regions, including Hawassa, takes three to seven working days depending on distance. "
         "The delivery fee is quoted per order based on weight and distance."),
        ("And inside Addis?",
         "Inside Addis Ababa, delivery usually takes one to two working days after payment is confirmed. "
         "It's free for orders above 50,000 birr; smaller orders pay a flat 1,500 birr."),
    ],
    [
        ("Can I return paint I didn't use?",
         "Yes, if it's unused, in its original packaging and you return it within 14 days with the receipt. "
         "Paint mixed to a custom colour can't be returned."),
    ],
    [
        ("Do you accept Telebirr?",
         "Yes. We accept Telebirr, bank transfer to Commercial Bank of Ethiopia or Awash Bank, and cash at the showroom."),
        ("How do I open a business account?",
         "Send a copy of your trade licence and TIN certificate to sales@example.com. "
         "Business accounts get 3 to 8 percent volume discounts, and approved accounts can pay within 30 days."),
    ],
]


def seed_documents(db) -> None:
    cohere = CohereService()
    parser = ParserService()
    # A mix of file types (.md, .txt, .pdf), read by the same parser as admin uploads.
    files = sorted(p for p in DATA_DIR.iterdir() if p.suffix.lower() in {".md", ".txt", ".pdf", ".docx"})
    for path in files:
        content = path.read_bytes()
        content_hash = parser.file_hash(content)
        if db.query(Document).filter(Document.file_hash == content_hash).first():
            log.info("Skip %s (already loaded)", path.name)
            continue
        chunks = parser.chunk_text(parser.extract_text(path.name, content))
        vectors = cohere.embed(chunks)
        category = CATEGORIES.get(path.name, "General")
        doc = Document(filename=path.name, file_hash=content_hash, category=category, source_type="file")
        db.add(doc)
        db.flush()
        from models import VectorEntry
        for chunk, vector in zip(chunks, vectors):
            db.add(VectorEntry(doc_id=doc.id, content=chunk, embedding=vector, metadata_json={"category": category}))
        db.commit()
        log.info("Loaded %s (%d sections)", path.name, len(chunks))


def seed_conversations(db) -> None:
    db.query(ChatSession).filter(ChatSession.is_demo.is_(True)).delete(synchronize_session=False)
    db.commit()
    start = datetime.utcnow() - timedelta(days=2)
    for n, conversation in enumerate(SAMPLE_CONVERSATIONS):
        when = start + timedelta(hours=5 * n)
        session = ChatSession(id=str(uuid.uuid4()), title=conversation[0][0][:60], is_demo=True,
                              created_at=when, updated_at=when)
        db.add(session)
        for turn, (question, answer) in enumerate(conversation):
            db.add(ChatHistory(session_id=session.id, query=question, answer=answer, context_used=[],
                               timestamp=when + timedelta(minutes=turn)))
    db.commit()
    log.info("Created %d sample conversations", len(SAMPLE_CONVERSATIONS))


if __name__ == "__main__":
    init_db()
    database = SessionLocal()
    try:
        seed_documents(database)
        seed_conversations(database)
    finally:
        database.close()
