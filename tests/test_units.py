from services import ParserService, chat_title, parse_answer


def test_parse_answer_with_follow_ups():
    answer, follow = parse_answer("Yes, we do.\nFOLLOW-UPS:\n- Is it free\n2. Where is the warehouse?")
    assert answer == "Yes, we do."
    assert follow == ["Is it free?", "Where is the warehouse?"]


def test_parse_answer_without_follow_ups():
    assert parse_answer("Just an answer.") == ("Just an answer.", [])


def test_chunking_respects_size():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 120 for i in range(10))
    chunks = ParserService.chunk_text(text, size=1500, overlap=200)
    assert len(chunks) > 1 and all(len(c) <= 1800 for c in chunks)


def test_chat_title_is_short():
    assert chat_title("one two three four five six seven eight nine").endswith("…")
