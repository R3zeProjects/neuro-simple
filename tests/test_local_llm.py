"""Deterministic AI integration tests without downloading model weights."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import tempfile
import unittest

from nexus_simple import NexusMemory
from nexus_simple.local_llm import LocalLLMConfig, LocalLLMClient


class _ChatHandler(BaseHTTPRequestHandler):
    requests: list[dict] = []

    def do_POST(self):  # noqa: N802 - stdlib handler API
        length = int(self.headers.get("Content-Length", "0"))
        type(self).requests.append(json.loads(self.rfile.read(length)))
        body = json.dumps({
            "choices": [{"message": {"role": "assistant", "content": "fixture answer"}}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 2},
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format, *_args):
        pass


class LocalAIIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _ChatHandler.requests = []
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _ChatHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.endpoint = f"http://127.0.0.1:{cls.server.server_port}/v1/chat/completions"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def setUp(self):
        _ChatHandler.requests.clear()

    def test_local_client_openai_compatible_contract(self):
        client = LocalLLMClient(LocalLLMConfig(endpoint_url=self.endpoint, model="tiny-fixture"))
        reply = client.chat("system rules", "user question")

        self.assertEqual(reply.text, "fixture answer")
        self.assertEqual((reply.prompt_tokens, reply.completion_tokens), (9, 2))
        sent = _ChatHandler.requests[-1]
        self.assertEqual(sent["model"], "tiny-fixture")
        self.assertEqual(sent["messages"][1]["content"], "user question")
        self.assertEqual(sent["chat_template_kwargs"], {"enable_thinking": False})

    def test_nexus_chat_uses_retrieved_memory_and_remembers_turn(self):
        with tempfile.TemporaryDirectory() as folder:
            with NexusMemory(
                save_dir=folder,
                llm_url=self.endpoint,
                llm_model="tiny-fixture",
                embed_provider="hash_offline",
                use_bpcn=False,
            ) as memory:
                memory.ingest("The test reactor status is green.")
                result = memory.chat("What is the test reactor status?")
                self.assertEqual(result["answer"], "fixture answer")
                sent = _ChatHandler.requests[-1]
                prompt = sent["messages"][1]["content"]
                self.assertIn("test reactor", prompt.lower())


if __name__ == "__main__":
    unittest.main()
