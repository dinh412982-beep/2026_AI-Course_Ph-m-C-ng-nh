import json
import unittest
from unittest.mock import patch

import app


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


class AgentTests(unittest.TestCase):
    def setUp(self):
        app._SESSIONS.clear()

    def test_function_call_round_trip(self):
        responses = [
            {
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": [{
                            "functionCall": {
                                "name": "search_similar",
                                "args": {"query": "xe máy vượt đèn đỏ", "top_k": 2},
                            }
                        }],
                    },
                    "finishReason": "STOP",
                }]
            },
            {
                "candidates": [{
                    "content": {"parts": [{"text": "Theo dữ liệu, đã truy xuất Điều 7."}]},
                    "finishReason": "STOP",
                }]
            },
        ]

        with patch.object(app.urllib.request, "urlopen", side_effect=[FakeResponse(x) for x in responses]):
            with patch.object(app, "search_similar", return_value=[{
                "category": "Nhóm 1",
                "content": "Điều 7 Khoản 7: không chấp hành đèn tín hiệu.",
                "similarity": 0.91,
            }]):
                answer, matches = app.generate_agent_answer(
                    "Xe máy vượt đèn đỏ bị phạt bao nhiêu?", [], "test-key"
                )

        self.assertIn("Điều 7", answer)
        self.assertEqual(len(matches), 1)

    def test_sessions_are_isolated(self):
        app.save_session_turn("a", "Xe máy vượt đèn đỏ", "Trả lời A")
        app.save_session_turn("b", "Xin chào", "Trả lời B")

        self.assertEqual(app.get_session_history("a")[0]["answer"], "Trả lời A")
        self.assertEqual(app.get_session_history("b")[0]["answer"], "Trả lời B")
        self.assertNotIn("Xe máy", app.get_session_history("b")[0]["question"])

    def test_direct_gemini_response_without_tool(self):
        response = {
            "candidates": [{
                "content": {"parts": [{"text": "Xin chào, tôi có thể hỗ trợ tra cứu luật giao thông."}]},
                "finishReason": "STOP",
            }]
        }
        with patch.object(app.urllib.request, "urlopen", return_value=FakeResponse(response)):
            answer, matches = app.generate_agent_answer("Xin chào", [], "test-key")

        self.assertIn("hỗ trợ tra cứu", answer)
        self.assertEqual(matches, [])


if __name__ == "__main__":
    unittest.main()
