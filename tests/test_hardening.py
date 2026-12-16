"""Proxy address handling, PDF table text, and removal of old visitor chats."""
from datetime import datetime, timedelta
from types import SimpleNamespace

import config
from ratelimit import client_ip
from services import ParserService


def _request(forwarded=None, host="10.0.0.9"):
    headers = {"x-forwarded-for": forwarded} if forwarded else {}
    return SimpleNamespace(headers=headers, client=SimpleNamespace(host=host))


def test_client_ip_ignores_forged_entries_when_hops_are_set(monkeypatch):
    monkeypatch.setattr(config, "TRUSTED_PROXY_HOPS", 1)
    # The caller wrote 6.6.6.6; our proxy appended the real address at the end.
    assert client_ip(_request("6.6.6.6, 203.0.113.7")) == "203.0.113.7"
    monkeypatch.setattr(config, "TRUSTED_PROXY_HOPS", 2)
    assert client_ip(_request("6.6.6.6, 203.0.113.7, 10.1.1.1")) == "203.0.113.7"


def test_client_ip_falls_back_without_header_or_with_short_chain(monkeypatch):
    monkeypatch.setattr(config, "TRUSTED_PROXY_HOPS", 2)
    assert client_ip(_request(None)) == "10.0.0.9"
    assert client_ip(_request("203.0.113.7")) == "203.0.113.7"


def test_client_ip_legacy_mode_uses_first_entry(monkeypatch):
    monkeypatch.setattr(config, "TRUSTED_PROXY_HOPS", 0)
    assert client_ip(_request("198.51.100.1, 203.0.113.7")) == "198.51.100.1"


def test_table_rows_stay_on_one_line():
    raw = ("Prices\n\n   Product                         Unit              Price (birr)\n\n"
           "   Reinforcement bar, 12 mm        12 m length            1,180\n\n\n\n   Cement      bag     1,450\n")
    text = ParserService.tidy_layout_text(raw)
    assert "Reinforcement bar, 12 mm | 12 m length | 1,180" in text
    assert "\n\n\n" not in text


def test_price_list_pdf_keeps_price_next_to_product():
    import pathlib
    pdf = pathlib.Path(__file__).parent.parent / "demo_data" / "price-list-2026.pdf"
    text = ParserService.extract_text(pdf.name, pdf.read_bytes())
    row = next(line for line in text.splitlines() if line.startswith("Reinforcement bar, 12 mm"))
    assert "1,180" in row and "12 m length" in row


def test_purge_removes_only_old_visitor_chats(app_client):
    import main
    from models import ChatSession, SessionLocal
    db = SessionLocal()
    try:
        old = datetime.utcnow() - timedelta(days=config.VISITOR_CHAT_RETENTION_DAYS + 5)
        db.add_all([
            ChatSession(id="purge-old-visitor", title="old visitor", updated_at=old),
            ChatSession(id="purge-old-demo", title="old sample", is_demo=True, updated_at=old),
            ChatSession(id="purge-old-internal", title="old admin", is_internal=True, updated_at=old),
            ChatSession(id="purge-new-visitor", title="new visitor", updated_at=datetime.utcnow()),
        ])
        db.commit()
        assert main.purge_old_visitor_chats() >= 1
        ids = {s.id for s in db.query(ChatSession).filter(ChatSession.id.like("purge-%")).all()}
        assert ids == {"purge-old-demo", "purge-old-internal", "purge-new-visitor"}
    finally:
        db.query(ChatSession).filter(ChatSession.id.like("purge-%")).delete(synchronize_session=False)
        db.commit()
        db.close()
