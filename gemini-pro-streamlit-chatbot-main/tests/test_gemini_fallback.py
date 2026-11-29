import unittest

from google.genai.errors import APIError

from gemini_fallback import generate_with_fallback, send_chat_message


def unavailable_error():
    return APIError(
        503,
        {"error": {"code": 503, "message": "Model busy", "status": "UNAVAILABLE"}},
    )


class FakeChat:
    def __init__(self, response=None, error=None, history=None):
        self.response = response
        self.error = error
        self.history = history or []
        self.sent_messages = []

    def get_history(self):
        return self.history

    def send_message(self, message):
        self.sent_messages.append(message)
        if self.error:
            raise self.error
        return self.response


class FakeChats:
    def __init__(self, chats):
        self.chats = chats
        self.created = []

    def create(self, model, history):
        self.created.append((model, history))
        return self.chats.pop(0)


class FakeModels:
    def __init__(self, responses):
        self.responses = responses
        self.requested_models = []

    def generate_content(self, model, contents):
        self.requested_models.append((model, contents))
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class FakeClient:
    def __init__(self, chats=None, responses=None):
        self.chats = FakeChats(chats or [])
        self.models = FakeModels(responses or [])


class GeminiFallbackTests(unittest.TestCase):
    def test_chat_uses_fallback_and_keeps_history(self):
        history = ["prior turn"]
        primary_chat = FakeChat(error=unavailable_error(), history=history)
        fallback_chat = FakeChat(response="answer")
        client = FakeClient(chats=[fallback_chat])

        response, selected_chat, model = send_chat_message(
            client,
            primary_chat,
            "gemini-3.6-flash",
            "new question",
            ("gemini-3.5-flash-lite",),
        )

        self.assertEqual(response, "answer")
        self.assertIs(selected_chat, fallback_chat)
        self.assertEqual(model, "gemini-3.5-flash-lite")
        self.assertEqual(client.chats.created, [("gemini-3.5-flash-lite", history)])
        self.assertEqual(fallback_chat.sent_messages, ["new question"])

    def test_non_503_chat_error_is_not_retried(self):
        primary_chat = FakeChat(error=APIError(400, {"error": {"code": 400}}))
        client = FakeClient()

        with self.assertRaises(APIError):
            send_chat_message(
                client,
                primary_chat,
                "gemini-3.6-flash",
                "new question",
                ("gemini-3.5-flash-lite",),
            )

        self.assertEqual(client.chats.created, [])

    def test_generation_falls_back_when_primary_is_busy(self):
        client = FakeClient(
            responses=[
                unavailable_error(),
                "answer",
            ]
        )

        response, model = generate_with_fallback(
            client,
            "question",
            "gemini-3.6-flash",
            ("gemini-3.5-flash-lite",),
        )

        self.assertEqual(response, "answer")
        self.assertEqual(model, "gemini-3.5-flash-lite")
        self.assertEqual(
            [model for model, _ in client.models.requested_models],
            ["gemini-3.6-flash", "gemini-3.5-flash-lite"],
        )


if __name__ == "__main__":
    unittest.main()
