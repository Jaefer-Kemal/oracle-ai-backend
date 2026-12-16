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

from models import ChatHistory, ChatSession, Document, SessionLocal, VectorEntry, init_db
from services import CohereService, ParserService

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("seed")

DATA_DIR = pathlib.Path(__file__).parent / "demo_data"

CATEGORIES = {
    "company-overview.md": "Company",
    "delivery.md": "Delivery",
    "delivery-zones-and-fees.md": "Delivery",
    "price-list-2026.pdf": "Pricing",
    "returns-warranty.md": "Returns",
    "warranty-claims.md": "Returns",
    "showroom-hours.txt": "Locations",
    "holidays-and-schedule.md": "Locations",
    "products-reinforcement-bar.md": "Products",
    "products-cement.md": "Products",
    "products-roofing-and-tiles.md": "Products",
    "products-paint-clearcoat.md": "Products",
    "quotes-and-bulk-orders.md": "Sales",
    "business-accounts-and-credit.md": "Sales",
    "contractor-faq.md": "Sales",
    "complaints-and-contact.md": "Support",
    "amharic-delivery-and-payment.md": "Amharic",
}

FALLBACK = "I couldn't find that in our documents. Please contact our team and we'll help you directly."

SAMPLE_CONVERSATIONS = [
    [
        ("How long does delivery to Hawassa take?",
         "Delivery to other regions, including Hawassa, takes three to seven working days depending on distance. "
         "For Hawassa a full truck usually takes three to four days. The delivery fee is quoted per order based on weight and distance."),
        ("And inside Addis?",
         "Inside Addis Ababa, delivery usually takes one to two working days after payment is confirmed. "
         "It's free for orders above 50,000 birr; smaller orders pay a flat 1,500 birr."),
    ],
    [
        ("Can I return paint I didn't use?",
         "Yes, if it's an unopened bucket in its original packaging and you return it within 14 days with the receipt. "
         "Paint mixed to a custom colour can't be returned."),
    ],
    [
        ("Do you accept Telebirr?",
         "Yes. We accept Telebirr, bank transfer to Commercial Bank of Ethiopia or Awash Bank, and cash at the showroom."),
        ("How do I open a business account?",
         "Send a copy of your trade licence and TIN certificate to sales@example.com. "
         "Business accounts get 3 to 8 percent volume discounts, and approved accounts can pay within 30 days."),
    ],
    [
        ("How much is 16 mm rebar?",
         "A 12 m length of 16 mm NorthSteel reinforcement bar costs 2,080 birr including VAT. "
         "Quotes are valid for 7 days because prices follow the exchange rate."),
        ("Do you cut it for me?",
         "Yes, cutting is available at the Kality warehouse for a small fee. Cut steel can't be returned."),
        ("Can someone check how many bars I need?",
         "Yes. Send your drawings to sales@example.com, or book a free site visit inside Addis Ababa by phone."),
    ],
    [
        ("ወደ ሀዋሳ ማድረስ ስንት ቀን ይወስዳል?",
         "ወደ ሀዋሳ ማድረስ እንደ ርቀቱ ከሶስት እስከ ሰባት የስራ ቀናት ይወስዳል። ክፍያው እንደ ክብደቱ እና ርቀቱ ለእያንዳንዱ ትዕዛዝ ይነገራል።"),
    ],
    [
        ("My roofing sheets arrived scratched. What do I do?",
         "Write the damage on the delivery note before signing and send photos to sales@example.com within 24 hours. "
         "We replace damaged items free of charge."),
    ],
    [
        ("Who is the president of the United States?", FALLBACK),
    ],
]


def seed_documents(db) -> None:
    from models import VectorEntry
    cohere = CohereService()
    parser = ParserService()
    # A mix of file types (.md, .txt, .pdf), read by the same parser as admin uploads.
    files = sorted(p for p in DATA_DIR.iterdir() if p.suffix.lower() in {".md", ".txt", ".pdf", ".docx"})
    for path in files:
        content = path.read_bytes()
        content_hash = parser.file_hash(content)
        chunks = parser.chunk_text(parser.extract_text(path.name, content))
        existing = db.query(Document).filter(Document.file_hash == content_hash).first()
        if existing:
            stored = sorted(e.content for e in existing.embeddings)
            if stored == sorted(chunks):
                log.info("Skip %s (already loaded)", path.name)
                continue
            # Same file, but the parser now reads it differently (for example PDF tables): load it again.
            db.delete(existing)
            db.commit()
            log.info("Reloading %s (the parser output changed)", path.name)
        vectors = cohere.embed(chunks)
        category = CATEGORIES.get(path.name, "General")
        doc = Document(filename=path.name, file_hash=content_hash, category=category, source_type="file")
        db.add(doc)
        db.flush()
        for chunk, vector in zip(chunks, vectors):
            db.add(VectorEntry(doc_id=doc.id, content=chunk, embedding=vector, metadata_json={"category": category}))
        db.commit()
        log.info("Loaded %s (%d sections)", path.name, len(chunks))


# Answers staff typed in the dashboard (source_type "manual"), to show the Files / Typed answers filter.
TYPED_ANSWERS = [
    ("Typed answer: sales phone number",
     "Question: What is the sales phone number?\nAnswer: Call the sales desk on +251 11 000 0000 from 8:30 to 17:30, Monday to Saturday. "
     "For after-hours orders, send a message to sales@example.com and we reply the next morning."),
    ("Typed answer: payment by Telebirr",
     "Question: Can I pay for a delivery order with Telebirr?\nAnswer: Yes. Pay with Telebirr before dispatch and send the confirmation message to sales@example.com. "
     "The order is released the same day."),
]


def seed_typed_answers(db, cohere: CohereService, parser: ParserService) -> None:
    for title, text in TYPED_ANSWERS:
        content_hash = parser.file_hash(text.encode("utf-8"))
        if db.query(Document).filter(Document.file_hash == content_hash).first():
            continue
        vector = cohere.embed([text])[0]
        doc = Document(filename=title, file_hash=content_hash, category="Typed answers", source_type="manual")
        db.add(doc)
        db.flush()
        db.add(VectorEntry(doc_id=doc.id, content=text, embedding=vector, metadata_json={"title": title}))
        db.commit()
        log.info("Added typed answer: %s", title)


def sources_for(db, cohere: CohereService, question: str) -> list:
    """The passages the assistant would use for this question, in the same shape the live /query saves."""
    vector = cohere.embed([question], "search_query")[0]
    rows = (db.query(VectorEntry, VectorEntry.embedding.cosine_distance(vector).label("dist"))
            .join(Document).filter(Document.is_deleted.is_(False)).order_by("dist").limit(12).all())
    if not rows:
        return []
    ranked = cohere.rerank(question, [r.VectorEntry.content for r in rows], 4)
    if ranked is None:
        return []
    picked = [(rows[i].VectorEntry, score) for i, score in ranked if score >= 0.1]
    return [{"id": v.id, "doc_id": v.doc_id, "content": v.content, "score": round(float(score), 3),
             "filename": v.document.filename} for v, score in picked]


def seed_conversations(db, cohere: CohereService) -> None:
    db.query(ChatSession).filter(ChatSession.is_demo.is_(True)).delete(synchronize_session=False)
    db.commit()
    start = datetime.utcnow() - timedelta(days=4)
    for n, conversation in enumerate(SAMPLE_CONVERSATIONS):
        when = start + timedelta(hours=13 * n)
        session = ChatSession(id=str(uuid.uuid4()), title=conversation[0][0][:60], is_demo=True,
                              created_at=when, updated_at=when)
        db.add(session)
        for turn, (question, answer) in enumerate(conversation):
            db.add(ChatHistory(session_id=session.id, query=question, answer=answer,
                               context_used=[] if answer == FALLBACK else sources_for(db, cohere, question),
                               timestamp=when + timedelta(minutes=turn)))
    db.commit()
    log.info("Created %d sample conversations", len(SAMPLE_CONVERSATIONS))


if __name__ == "__main__":
    init_db()
    database = SessionLocal()
    try:
        seed_documents(database)
        seed_typed_answers(database, CohereService(), ParserService())
        seed_conversations(database, CohereService())
    finally:
        database.close()
