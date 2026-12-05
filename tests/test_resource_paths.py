import tempfile
import unittest
from lexical_fixtures import LEXICAL_FIXTURES
from unittest.mock import patch
from nexus_simple import NexusMemory
from nexus_simple.local_llm import LocalLLMReply, LocalLLMClient


class ResourcePaths(unittest.TestCase):
    def make_memory(self, path, enabled):
        return NexusMemory(save_dir=path, embed_provider='hash_offline', use_bpcn=False,
                           literal_fact_reply=enabled)

    def test_literal_exact_and_default(self):
        for enabled in (False, True):
            with tempfile.TemporaryDirectory() as d, self.make_memory(d, enabled) as m:
                self.assertEqual(m.ingest('remember Reactor A|status|GREEN'), 'written')
                with patch.object(LocalLLMClient, 'chat', return_value=LocalLLMReply('GREEN', 20, 1, 1.0)) as call:
                    r = m.ask('lookup Reactor A|status')
                    self.assertEqual(r['answer'], 'GREEN')
                    self.assertEqual(r['mode'], 'exact_fact')
                    self.assertEqual(call.call_count, int(not enabled))
                    self.assertEqual(r['prompt_tokens'], 0 if enabled else 20)

    def test_fallbacks(self):
        with tempfile.TemporaryDirectory() as d, self.make_memory(d, True) as m:
            self.assertEqual(m.ingest('remember Reactor A|status|GREEN'), 'written')
            with patch.object(LocalLLMClient, 'chat', return_value=LocalLLMReply('fixture', 5, 1, 1.0)) as call:
                for q, opts in [('What is the status of Reactor A?', {}), ('lookup Unknown|status', {}), ('lookup Reactor A|status', {'system_prompt':'custom'})]:
                    self.assertEqual(m.ask(q, **opts)['answer'], 'fixture')
                self.assertEqual(call.call_count, 3)

    def test_unicode_and_revision(self):
        with tempfile.TemporaryDirectory() as d, self.make_memory(d, True) as m:
            self.assertEqual(m.ingest(LEXICAL_FIXTURES['test_resource_paths_7']), 'written')
            self.assertEqual(m.ingest(LEXICAL_FIXTURES['test_resource_paths_8']), 'written')
            with patch.object(LocalLLMClient, 'chat') as call:
                r=m.ask(LEXICAL_FIXTURES['test_resource_paths_9'])
                self.assertEqual(r['answer'], LEXICAL_FIXTURES['test_resource_paths_10'])
                call.assert_not_called()

    def test_hybrid_not_bypassed(self):
        with tempfile.TemporaryDirectory() as d, self.make_memory(d, True) as m:
            self.assertEqual(m.ingest('remember Reactor A|status|GREEN'), 'written')
            m.ingest('Reactor A status RED.', trusted=False)
            with patch.object(LocalLLMClient, 'chat', return_value=LocalLLMReply('fixture', 5, 1, 1.0)) as call:
                r=m.ask('lookup Reactor A|status')
                self.assertEqual(r['mode'], 'hybrid_fact+vec')
                self.assertEqual(r['answer'], 'fixture')
                call.assert_called_once()

if __name__ == '__main__':
    unittest.main()
