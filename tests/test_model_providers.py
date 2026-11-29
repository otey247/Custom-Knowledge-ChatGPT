import json
import unittest
from contextlib import ExitStack
from unittest.mock import patch

import httpx2

import model_providers as providers


ANSWER = '{"claims":[{"text":"Pickup is Friday.","sources":[1]}]}'


class ModelProviderTests(unittest.TestCase):
    def models_with_transport(self, env, handle, stack):
        # Build the real adapters around a transport that never opens a network connection.
        client = httpx2.Client(transport=httpx2.MockTransport(handle))
        with patch.object(providers.httpx2, "Client", return_value=client):
            models, embeddings = providers.configured_models(env, stack)
        self.assertIsNone(embeddings)
        return models

    def test_claude_and_gemini_send_schema_and_only_the_selected_input(self):
        requests = []

        def handle(request):
            requests.append(request)
            if request.url.host == "api.anthropic.com":
                return httpx2.Response(200, json={
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": ANSWER}],
                })
            return httpx2.Response(200, json={"candidates": [{
                "finishReason": "STOP",
                "content": {"parts": [{"thought": True, "text": "private thinking"}, {"text": ANSWER}]},
            }]})

        with ExitStack() as stack:
            models = self.models_with_transport(
                {"ANTHROPIC_API_KEY": "fake-claude", "GEMINI_API_KEY": "fake-gemini"}, handle, stack,
            )
            self.assertEqual([model.provider for model in models], ["anthropic", "gemini"])
            for model in models:
                self.assertEqual(model.generate('{"question":"Pickup?"}'), ANSWER)

        claude, gemini = requests
        self.assertEqual(claude.url.path, "/v1/messages")
        self.assertEqual(claude.headers["x-api-key"], "fake-claude")
        self.assertIn("anthropic-version", claude.headers)
        claude_body = json.loads(claude.content)
        self.assertEqual(claude_body["output_config"]["format"]["schema"], providers.ANSWER_SCHEMA)
        self.assertEqual(claude_body["messages"], [{"role": "user", "content": '{"question":"Pickup?"}'}])
        self.assertEqual(gemini.url.path, "/v1beta/models/gemini-3.8-flash:generateContent")
        self.assertEqual(gemini.headers["x-goog-api-key"], "fake-gemini")
        self.assertNotIn("fake-gemini", str(gemini.url))
        gemini_body = json.loads(gemini.content)
        self.assertEqual(gemini_body["generationConfig"]["responseJsonSchema"], providers.ANSWER_SCHEMA)
        self.assertEqual(gemini_body["contents"][0]["parts"][0]["text"], '{"question":"Pickup?"}')
        self.assertIn("systemInstruction", gemini_body)

    def test_ollama_checks_model_location_before_sending_evidence(self):
        requests = []

        def handle(request):
            requests.append(request)
            if request.url.path == "/api/show":
                name = json.loads(request.content)["model"]
                return httpx2.Response(200, json={"remote_host": "https://example.com"} if name == "remote" else {})
            return httpx2.Response(200, json={"done": True, "done_reason": "stop", "message": {"content": ANSWER}})

        with ExitStack() as stack:
            models = self.models_with_transport({
                "OLLAMA_MODELS": "local:tag,remote,local:tag",
                "OLLAMA_BASE_URL": "http://localhost:11500",
            }, handle, stack)
            self.assertEqual([model.id for model in models], ["ollama:local:tag", "ollama:remote"])
            self.assertEqual(models[0].generate("fixture source"), ANSWER)
            with self.assertRaises(providers.RemoteOllamaModel):
                models[1].generate("must remain private")

        self.assertEqual([request.url.path for request in requests], ["/api/show", "/api/chat", "/api/show"])
        self.assertTrue(all(str(request.url).startswith("http://127.0.0.1:11500/") for request in requests))
        self.assertNotIn(b"must remain private", b"".join(request.content for request in requests))
        self.assertEqual(json.loads(requests[1].content)["format"], providers.ANSWER_SCHEMA)

    def test_ollama_disallows_external_endpoints(self):
        for address in ("https://ollama.com", "http://127.0.0.1.example.com",
                        "http://user:password@localhost", "http://localhost/path"):
            with self.subTest(address=address), ExitStack() as stack:
                with self.assertRaisesRegex(ValueError, "HTTP loopback"):
                    providers.configured_models({"OLLAMA_MODEL": "local", "OLLAMA_BASE_URL": address}, stack)

    def test_incomplete_cloud_answer_is_rejected_even_with_valid_json(self):
        def handle(request):
            return httpx2.Response(200, json={"candidates": [{
                "finishReason": "MAX_TOKENS",
                "content": {"parts": [{"text": ANSWER}]},
            }]})

        with ExitStack() as stack:
            model, = self.models_with_transport({"GOOGLE_API_KEY": "fake"}, handle, stack)
            with self.assertRaises(providers.IncompleteAnswer):
                model.generate("fixture question")


if __name__ == "__main__":
    unittest.main()
