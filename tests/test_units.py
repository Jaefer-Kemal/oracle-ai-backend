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


class _StubLLM:
    def __init__(self, reply):
        self.reply = reply

    def generate(self, prompt, *, max_tokens=700, temperature=0.3):
        return self.reply


def _defaults():
    import json
    from models import DEFAULT_SETTINGS
    return json.loads(DEFAULT_SETTINGS["suggested_questions"])


def _with_default_settings():
    from models import DEFAULT_SETTINGS
    from services import settings
    settings.values.update(DEFAULT_SETTINGS)


def test_answered_question_keeps_its_own_follow_ups():
    from services import AIService
    _with_default_settings()
    reply = "Delivery takes one to two days.\nFOLLOW-UPS:\n- Is delivery free?\n- Can I pick up?"
    answer, follow, mode = AIService(llm=_StubLLM(reply)).answer("Delivery time?", ["Delivery takes 1-2 days."], [])
    assert mode == "semantic"
    assert follow == ["Is delivery free?", "Can I pick up?"]


def test_off_topic_question_gets_the_starter_questions():
    from services import AIService
    _with_default_settings()
    reply = "I can only help with questions about our products.\nFOLLOW-UPS:\n- What food do you like?\n- Where can I eat?"
    answer, follow, mode = AIService(llm=_StubLLM(reply)).answer("I want to eat", [], [])
    assert mode == "conversational"
    assert follow == _defaults() and len(follow) == 5


def test_unanswered_question_gets_the_starter_questions():
    from models import DEFAULT_SETTINGS
    from services import AIService
    _with_default_settings()
    reply = "That isn't covered. " + DEFAULT_SETTINGS["fallback_message"] + "\nFOLLOW-UPS:\n- Do you sell cars?"
    answer, follow, mode = AIService(llm=_StubLLM(reply)).answer("Do you sell cars?", ["Cement and steel."], [])
    assert mode == "fallback"
    assert follow == _defaults()
