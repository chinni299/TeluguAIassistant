from fastapi.testclient import TestClient

from app.brain.llm_engine import LLMEngine
from app.calls.call_manager import CallManager
from app.conversation.conversation_manager import ConversationManager
from app.conversation.urgency import is_urgent
from app.database.db_manager import DatabaseManager
from app.main import app


def test_greeting_asks_purpose_and_relation():
    engine = LLMEngine()
    greeting = engine.get_greeting()
    assert "నాయుడు" in greeting
    assert "ఎవరు మాట్లాడుతున్నారు" in greeting
    assert "ఏమవుతారో" in greeting


def test_hello_after_greeting_does_not_repeat_full_greeting():
    engine = LLMEngine()
    engine.get_greeting()
    reply = engine.get_reply("హలో హలో")
    assert "నేను వింటున్నాను" in reply
    assert "AI అసిస్టెంట్" not in reply


def test_relation_phrase_not_captured_as_caller_name():
    engine = LLMEngine()
    r1 = engine.get_reply("నేను నా దగ్గర వాళ్ళ అన్నయ్య మాట్లాడుతున్నాను")
    assert engine.relationship == "brother"
    assert engine.caller_name is None
    assert "అన్నగారు" in r1
    r2 = engine.get_reply("హలో హు")
    assert "అన్నగారు" in r2
    assert "ఏమవుతారో" not in r2
    r3 = engine.get_reply("ఎందుకు మాట్లాడారు")
    assert "AI అసిస్టెంట్‌గా" in r3


def test_mother_respectful_and_urgent_check():
    engine = LLMEngine()
    reply = engine.get_reply("నమస్కారం, నేను అమ్మ మాట్లాడుతున్నాను")
    assert engine.relationship == "mother"
    assert "అమ్మగారు నమస్కారం" in reply
    assert "అత్యవసరమా" in reply


def test_sister_asks_about_children_and_urgency():
    engine = LLMEngine()
    reply = engine.get_reply("హలో, నేను అక్క మాట్లాడుతున్నాను")
    assert engine.relationship == "sister"
    assert "అక్క గారు నమస్కారం" in reply
    assert "పిల్లలు" in reply
    assert "అత్యవసరంగా" in reply


def test_friend_asks_name_then_promises_to_inform():
    engine = LLMEngine()
    r1 = engine.get_reply("నేను నాయుడు ఫ్రెండ్ ని")
    assert engine.relationship == "friend"
    assert "పేరు" in r1

    r2 = engine.get_reply("నా పేరు కార్తీక్")
    assert engine.caller_name == "కార్తీక్"
    assert "కార్తీక్" in r2
    assert "తెలియజేస్తాను" in r2


def test_lover_respectful_reply():
    engine = LLMEngine()
    reply = engine.get_reply("నేను తన లవర్ ని మాట్లాడుతున్నాను")
    assert engine.relationship == "lover"
    assert "నమస్కారం" in reply
    assert "తెలియజేస్తాను" in reply


def test_urgent_detection_and_notification_not_swallowed(tmp_path, monkeypatch):
    db = DatabaseManager(database_path=tmp_path / "test_calls.db")
    sent_alerts = []

    monkeypatch.setattr(
        "app.calls.call_manager.send_urgent_alert",
        lambda msg, async_dispatch=True: sent_alerts.append(msg)
        or {"telegram": True, "whatsapp": False},
    )
    monkeypatch.setattr(
        "app.calls.call_manager.synthesize",
        lambda text, output_path: output_path,
    )

    cm = CallManager(database=db)
    cm.output_dir = tmp_path
    cm.create_call(call_id="call-urgent-1", caller_phone="+919876543210")

    res = cm.process_caller_speech(
        "call-urgent-1",
        "నేను అమ్మ మాట్లాడుతున్నాను, చాలా అర్జెంట్ గా మాట్లాడాలి",
        async_alert=False,
    )

    assert res["is_urgent"] is True
    assert res["newly_urgent"] is True
    assert len(sent_alerts) == 1
    assert "అత్యవసర కాల్" in sent_alerts[0]
    assert "+919876543210" in sent_alerts[0]
    assert "అమ్మగారు" in sent_alerts[0]

    # Second urgent turn on same call should not spam duplicate alert
    res2 = cm.process_caller_speech(
        "call-urgent-1",
        "వెంటనే కాల్ చేయమని చెప్పండి",
        async_alert=False,
    )
    assert res2["is_urgent"] is True
    assert res2["newly_urgent"] is False
    assert len(sent_alerts) == 1


def test_urgency_keywords():
    assert is_urgent("చాలా అర్జెంట్ విషయం") is True
    assert is_urgent("urgent ga matladali") is True
    assert is_urgent("రేపు కలుద్దాం") is False


def test_urgent_with_caller_name_does_not_reask_name():
    engine = LLMEngine()
    reply = engine.get_reply(
        "నేను రవిని మాట్లాడుతున్నాను నాయుడుగారితో నేను అర్జెంటుగా మాట్లాడాలి"
    )
    assert engine.caller_name == "రవిని"
    assert "రవిని" in reply
    assert "పేరు చెప్తే" not in reply


def test_conversation_manager_summary():
    conv = ConversationManager(call_id="c1", caller_phone="+911234567890")
    conv.get_greeting()
    res = conv.process_caller_text("నేను రవి, ఫ్రెండ్ ని, అర్జెంట్ పని ఉంది")
    assert res.newly_urgent is True
    summary = conv.format_call_summary()
    assert "అత్యవసర కాల్" in summary
    assert "+911234567890" in summary


def test_fastapi_endpoints_and_twilio_flow(monkeypatch, tmp_path):
    test_db = DatabaseManager(database_path=tmp_path / "api_test.db")
    monkeypatch.setattr("app.main.database", test_db)
    monkeypatch.setattr("app.main.call_manager.database", test_db)
    monkeypatch.setattr("app.main.call_manager.output_dir", tmp_path)
    monkeypatch.setattr(
        "app.calls.call_manager.synthesize",
        lambda text, output_path: str(tmp_path / "dummy.mp3"),
    )
    monkeypatch.setattr(
        "app.calls.call_manager.send_urgent_alert",
        lambda msg, async_dispatch=True: {"telegram": True, "whatsapp": False},
    )

    client = TestClient(app)

    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    assert health_res.json()["status"] == "healthy"

    chat_res = client.post("/api/chat", json={"message": "నమస్కారం"})
    assert chat_res.status_code == 200
    assert "నాయుడు" in chat_res.json()["reply"]

    incoming = client.post(
        "/api/telephony/twilio/incoming",
        data={"CallSid": "CA_TEST_001", "From": "+919000011111"},
    )
    assert incoming.status_code == 200
    assert "application/xml" in incoming.headers["content-type"]
    assert "<Gather" in incoming.text
    assert 'language="te-IN"' in incoming.text

    gather = client.post(
        "/api/telephony/twilio/gather?call_id=CA_TEST_001",
        data={"CallSid": "CA_TEST_001", "SpeechResult": "నేను అక్క మాట్లాడుతున్నాను"},
    )
    assert gather.status_code == 200
    assert "<Gather" in gather.text

    status_cb = client.post(
        "/api/telephony/twilio/status",
        data={"CallSid": "CA_TEST_001", "CallStatus": "completed"},
    )
    assert status_cb.status_code == 200
    assert status_cb.json()["status"] == "ended"

    exotel_passthru = client.get(
        "/api/telephony/exotel/passthru",
        params={"CallSid": "EX_TEST_001", "CallFrom": "+919888877777"},
    )
    assert exotel_passthru.status_code == 200
    assert exotel_passthru.text == "OK"

    with client.websocket_connect("/api/telephony/exotel/stream?sample-rate=8000") as ws:
        ws.send_json(
            {
                "event": "start",
                "stream_sid": "STR_001",
                "start": {"call_sid": "EX_WS_001", "from": "+919777766666"},
            }
        )
        ws.send_json({"event": "stop"})
