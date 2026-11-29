import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx2

import app
from knowledge import Chunk
from model_providers import AnswerModel


class WorkspaceAPITests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.chunks = [
            Chunk("guide.txt", "chunk 1", "Returns are accepted for 30 days."),
            Chunk("pickup.md", "chunk 1", "Pickup happens on Friday."),
            Chunk("pickup.md", "chunk 2", "Pickup starts at noon."),
        ]
        self.provider = Mock()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.dist = root / "dist"
        self.dist.mkdir()
        (self.dist / "index.html").write_text("<title>React app</title>", encoding="utf-8")
        (root / "private.txt").write_text("private source", encoding="utf-8")

    async def server(self, provider=None, mode="lexical", **options):
        backend = app.create_app(self.chunks, client=provider, mode=mode, static_dir=self.dist, **options)
        client = httpx2.AsyncClient(transport=httpx2.ASGITransport(app=backend), base_url="http://127.0.0.1:8000")
        self.addAsyncCleanup(client.aclose)
        return client

    def answer(self, claims):
        self.provider.responses.create.return_value = Mock(
            status="completed", output_text=json.dumps({"claims": claims})
        )

    async def test_library_and_reader_work_without_a_key(self):
        client = await self.server()
        res = await client.get("/api/workspace")
        self.assertEqual(res.headers["Cache-Control"], "no-store")
        self.assertEqual(res.json(), {
            "model": "gpt-6.2-sol", "mode": "lexical", "configured": False,
            "models": [], "default_model_id": None, "setup_message": app.MODEL_REQUIRED,
            "documents": [{"name": "guide.txt", "chunks": 1, "format": "txt"},
                          {"name": "pickup.md", "chunks": 2, "format": "md"}],
        })
        read = await client.get("/api/document", params={"name": "pickup.md"})
        self.assertEqual(read.json()["passages"][1], {"locator": "chunk 2", "text": self.chunks[2].text})
        for unknown in ("private.txt", "../private.txt", "/etc/passwd"):
            self.assertEqual((await client.get("/api/document", params={"name": unknown})).status_code, 404)

    async def test_serves_only_the_frontend_build(self):
        client = await self.server()
        self.assertIn("React app", (await client.get("/")).text)
        for url in ("/private.txt", "/app.py", "/.env.local", "/docs", "/openapi.json"):
            self.assertEqual((await client.get(url)).status_code, 404)

    async def test_lexical_no_evidence_and_credentials_needed_are_distinct(self):
        client = await self.server()
        self.assertEqual((await client.post("/api/ask", json={"question": "astronomy"})).json(), app.NO_EVIDENCE)
        res = await client.post("/api/ask", json={"question": "pickup"})
        self.assertEqual(res.status_code, 503)
        self.assertEqual(app.MODEL_REQUIRED, res.json()["detail"])

    async def test_hybrid_without_key_keeps_library_available(self):
        local = AnswerModel("ollama", "local", Mock())
        client = await self.server(mode="hybrid", models=[local])
        metadata = (await client.get("/api/workspace")).json()
        self.assertFalse(metadata["configured"])
        self.assertEqual(metadata["default_model_id"], local.id)
        res = await client.post("/api/ask", json={"question": "astronomy"})
        self.assertEqual(res.status_code, 503)
        self.assertIn("Hybrid retrieval", res.json()["detail"])
        local.generate.assert_not_called()

    async def test_explicit_model_and_default_route_to_exact_provider_without_fallback(self):
        first = AnswerModel("anthropic", "claude-example", Mock(return_value='{"claims":[]}'))
        second = AnswerModel("gemini", "gemini-example", Mock(return_value='{"claims":[]}'))
        client = await self.server(models=[first, second], default_model_id=second.id)
        metadata = (await client.get("/api/workspace")).json()
        self.assertEqual(metadata["default_model_id"], second.id)
        self.assertEqual(metadata["models"], [first.metadata(), second.metadata()])
        for fields in ({}, {"model_id": first.id}):
            self.assertEqual((await client.post("/api/ask", json={"question": "pickup", **fields})).status_code, 200)
        first.generate.assert_called_once()
        second.generate.assert_called_once()
        res = await client.post("/api/ask", json={"question": "pickup", "model_id": "ollama:unknown"})
        self.assertEqual(res.status_code, 422)
        first.generate.assert_called_once()
        second.generate.assert_called_once()
        first.generate.side_effect = RuntimeError("private upstream details")
        res = await client.post("/api/ask", json={"question": "pickup", "model_id": first.id})
        self.assertEqual(res.status_code, 502)
        self.assertIn("Claude", res.json()["detail"])
        self.assertNotIn("private upstream details", res.text)
        second.generate.assert_called_once()

    async def test_local_answer_keeps_citations_without_openai(self):
        local = AnswerModel("ollama", "local", Mock(return_value='{"claims":[{"text":"Pickup is Friday.","sources":[1]}]}'))
        client = await self.server(models=[local])
        res = await client.post("/api/ask", json={"question": "Friday pickup", "model_id": local.id})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["sources"][0]["source"], "pickup.md")
        self.assertEqual(json.loads(local.generate.call_args.args[0])["question"], "Friday pickup")

    async def test_citations_resolve_to_only_used_passages(self):
        self.answer([{"text": "Pickup is Friday.", "sources": [1, 1]}])
        client = await self.server(self.provider)
        res = await client.post("/api/ask", json={"question": "Friday pickup"})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json(), {
            "status": "answered", "claims": [{"text": "Pickup is Friday.", "sources": [1]}],
            "sources": [{"id": 1, "source": "pickup.md", "locator": "chunk 1", "text": self.chunks[1].text}],
        })
        self.assertTrue((await client.get("/api/workspace")).json()["configured"])
        req = self.provider.responses.create.call_args.kwargs
        self.assertFalse(req["store"])
        self.assertEqual(req["model"], app.DEFAULT_MODEL)
        self.assertEqual([x["role"] for x in req["input"]], ["developer", "user"])

    async def test_requests_never_carry_a_previous_question(self):
        self.answer([])
        client = await self.server(self.provider)
        for question in ("unique-first-question pickup", "returns"):
            self.assertEqual((await client.post("/api/ask", json={"question": question})).json(), app.NO_EVIDENCE)
        self.assertNotIn("unique-first-question", str(self.provider.responses.create.call_args.kwargs))

    async def test_rejects_invalid_answers_and_upstream_details(self):
        client = await self.server(self.provider)
        for ids in ([], [0], [3], [-1], [True], ["1"]):
            self.answer([{"text": "Unsupported.", "sources": ids}])
            res = await client.post("/api/ask", json={"question": "pickup"})
            self.assertEqual((res.status_code, res.json()["detail"]), (502, app.INVALID_ANSWER))
        for status, output in (("completed", "invalid"), ("incomplete", "partial")):
            self.provider.responses.create.return_value = Mock(status=status, output_text=output)
            self.assertEqual((await client.post("/api/ask", json={"question": "pickup"})).status_code, 502)
        self.provider.responses.create.side_effect = RuntimeError("upstream secret")
        res = await client.post("/api/ask", json={"question": "pickup"})
        self.assertEqual(res.status_code, 502)
        self.assertNotIn("upstream secret", res.text)

    async def test_browser_origin_host_and_content_type(self):
        client = await self.server(self.provider)
        for headers, expected in (
            ({"Host": "external.invalid"}, 400),
            ({"Origin": "https://external.invalid"}, 403),
            ({"Origin": "null"}, 403),
            ({"Sec-Fetch-Site": "cross-site"}, 403),
            ({"Content-Type": "text/plain"}, 415),
            ({"Origin": "http://127.0.0.1:8000"}, 200),
            ({"Origin": "http://localhost:5173"}, 200),
        ):
            with self.subTest(headers=headers):
                res = await client.post("/api/ask", headers=headers, json={"question": "astronomy"})
                self.assertEqual(res.status_code, expected)
        self.provider.responses.create.assert_not_called()

    async def test_invalid_questions_do_not_reach_provider(self):
        client = await self.server(self.provider)
        for payload in ({}, {"question": " "}, {"question": 1}, {"question": "x" * 8001},
                        {"question": "pickup", "history": "private value"}):
            res = await client.post("/api/ask", json=payload)
            self.assertEqual(res.status_code, 422)
            self.assertIsInstance(res.json()["detail"], str)
            self.assertNotIn("private value", res.text)
        self.provider.responses.create.assert_not_called()

    def test_entrypoint_binds_loopback_without_reading_credentials(self):
        with (
            patch.object(app, "load_dotenv") as load_env,
            patch.object(app.os, "environ", {"PORT": "8200"}),
            patch.object(app, "load_chunks", return_value=self.chunks) as load_chunks,
            patch.object(app.uvicorn, "run") as serve,
        ):
            app.main()
        load_env.assert_called_once_with(app.PROJECT_DIR / ".env.local", override=False)
        load_chunks.assert_called_once_with(app.DEFAULT_CORPUS)
        self.assertEqual(serve.call_args.kwargs["host"], "127.0.0.1")
        self.assertEqual(serve.call_args.kwargs["port"], 8200)


if __name__ == "__main__":
    unittest.main()
