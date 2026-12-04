"""Numerical regression tests; deterministic reference ranking and BM25."""
import math
import random
import unittest
from collections import Counter, defaultdict

import numpy as np
from nexus_simple import EvidenceIndex, EmbedderConfig, VectorDBConfig, VectorMemoryIndex
from nexus_simple.evidence import tokens
from nexus_simple.vector_store import _top_indices


class RetrievalTests(unittest.TestCase):
    def test_topk_reference(self):
        rng = np.random.default_rng(42)
        for scores in (rng.normal(size=4096).astype('f'), rng.integers(0, 20, 4096).astype('f'),
                       np.zeros(4096, dtype='f'), np.r_[np.nan, np.inf, np.arange(4094, dtype='f')]):
            for k in (1, 5, 100, 1024, 4096, 0, -1):
                np.testing.assert_array_equal(_top_indices(scores, k), np.argsort(scores)[::-1][:k])

    def test_vector_matrix_after_incremental_ingest(self):
        def embed(texts):
            return [np.random.default_rng(int(t)).normal(size=32).tolist() for t in texts]
        idx = VectorMemoryIndex(VectorDBConfig(backend='memory'), EmbedderConfig(provider='callable', custom_fn=embed))
        for start, end in ((0, 1500), (1500, 1600)):
            idx.add_many([(i, str(i), str(i)) for i in range(start, end)])
            matrix = np.asarray(idx.embedder.embed([str(i) for i in range(end)]), dtype=np.float32)
            scores = matrix @ np.asarray(idx.embedder.embed(['5'])[0], dtype=np.float32)
            expected = np.argsort(scores)[::-1][:5]
            hits = idx.search('5', 5)
            self.assertEqual([h.turn_id for h in hits], expected.tolist())
            np.testing.assert_array_equal([h.score for h in hits], scores[expected])
        idx.close()

    def test_bm25_reference(self):
        rng = random.Random(42)
        idx = EvidenceIndex()
        for i in range(120):
            idx.add(str(i), 'reactor sensor ' + rng.choice(('green', 'red', 'blue')) + ' ' + str(i % 11))
        counts = [Counter(tokens(ev.text)) for ev in idx.docs]
        lengths = [sum(c.values()) for c in counts]
        for q in ('reactor green', 'sensor 3', '', 'missing'):
            scores = defaultdict(float)
            n = len(counts); avg = max(1., sum(lengths) / n)
            for term in set(tokens(q)):
                df = sum(term in c for c in counts)
                if not df:
                    continue
                idf = math.log(1 + (n-df+.5)/(df+.5))
                for i, c in enumerate(counts):
                    if term in c:
                        tf = c[term]
                        scores[i] += idf*tf*2.2/(tf+1.2*(.25+.75*lengths[i]/avg))
            expected = sorted(scores.items(), key=lambda z: (-z[1], z[0]))[:5]
            self.assertEqual([(h.source, h.score) for h in idx.search(q, 5)],
                             [(idx.docs[i].source, s) for i, s in expected])

    def test_faiss_if_available(self):
        try:
            import faiss  # noqa: F401
        except ImportError:
            self.skipTest('FAISS optional')
        cfg = EmbedderConfig(provider='hash_offline', dim=32)
        idx = VectorMemoryIndex(VectorDBConfig(backend='faiss'), cfg)
        idx.add_many([(1, 's', 'reactor alpha'), (2, 's', 'beta sensor')])
        self.assertEqual(idx.search('reactor alpha', 1)[0].turn_id, 1)
        idx.close()


if __name__ == '__main__':
    unittest.main()
