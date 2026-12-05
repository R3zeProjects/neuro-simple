"""Exact reference comparisons for packed retrieval and SQLite vectors."""
import math
import random
import sqlite3
import struct
import tempfile
import unittest
from lexical_fixtures import LEXICAL_FIXTURES
from array import array
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from nexus_simple import EvidenceIndex, EmbedderConfig, NexusMemory, VectorDBConfig, VectorMemoryIndex
from nexus_simple import evidence, vector_store
from nexus_simple.vector_store import _decode_sqlite_blob, _encode_sqlite_blob, _token_hashes


class PackedEvidenceTests(unittest.TestCase):
    def test_dense_and_sparse_scores_exact(self):
        rng = random.Random(12)
        idx = EvidenceIndex()
        for i in range(6000):
            idx.add(str(i), 'reactor sensor ' + rng.choice(('green', 'red', 'blue')) + ' ' + str(i % 17))
        def check():
            for q in ('reactor green', 'sensor 3', 'missing', '', 'reactor sensor', 'green red blue', 'sensor 16'):
                for k in (1, 5, 100):
                    fast = idx.search(q, k)
                    with patch.object(evidence, '_np', None):
                        slow = idx.search(q, k)
                    self.assertEqual(fast, slow)
            # Independent BM25 computation with the reference formula.
            counts = [Counter(evidence.tokens(d.text)) for d in idx.docs]
            avg = max(1., sum(map(lambda c: sum(c.values()), counts)) / len(counts))
            scores = defaultdict(float)
            for term in set(evidence.tokens('reactor green')):
                df = sum(term in c for c in counts)
                idf = math.log(1+(len(counts)-df+.5)/(df+.5))
                for i,c in enumerate(counts):
                    if term in c:
                        tf=c[term];scores[i]+=idf*tf*2.2/(tf+1.2*(.25+.75*sum(c.values())/avg))
            expected=sorted(scores.items(),key=lambda z:(-z[1],z[0]))[:100]
            self.assertEqual([(h.source,h.score) for h in idx.search('reactor green',100)],[(idx.docs[i].source,s) for i,s in expected])
        check()
        idx.add('new','reactor green sensor unique.')
        check()

    def test_add_rolls_back_after_token_failure(self):
        idx=EvidenceIndex();idx.add('old','reactor green.')
        original=idx.search('reactor green');old_used=idx.used
        tokenizer=evidence.tokens
        def fail(text):
            if 'failme' in text: raise RuntimeError('injected')
            return tokenizer(text)
        with patch.object(evidence,'tokens',fail):
            with self.assertRaises(RuntimeError): idx.add('new','reactor green. failme.')
        self.assertEqual(idx.search('reactor green'),original)
        self.assertEqual(idx.used,old_used)
        self.assertEqual(idx.add('new','reactor green.'),1)



class PackedSQLiteTests(unittest.TestCase):
    def test_codec_roundtrip_and_legacy(self):
        raw = array('f', [0.] * 384).tobytes()
        packed = _encode_sqlite_blob(raw, True)
        self.assertLess(len(packed), len(raw))
        self.assertEqual(len(packed) % 4, 1)
        self.assertEqual(_decode_sqlite_blob(packed).tobytes(), raw)
        self.assertEqual(_encode_sqlite_blob(raw, False), raw)
        self.assertEqual(_decode_sqlite_blob(b'[1.0, 2.0]'), [1.,2.])
        legacy = b'[\x00\x80?'  # first byte '[' but valid raw float32
        self.assertEqual(_decode_sqlite_blob(legacy).tobytes(), legacy)
        corrupt = packed[:4] + struct.pack('<I', 0xffffffff) + packed[8:]
        with self.assertRaises(ValueError):
            _decode_sqlite_blob(corrupt)
        corrupt = packed[:8] + b'\x00' * (len(packed) - 8)
        with self.assertRaises((ValueError, __import__('zlib').error)):
            _decode_sqlite_blob(corrupt)

    def test_mixed_rows_reopen_and_rank(self):
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder)/'vectors.db')
            cfg = EmbedderConfig(provider='hash_offline', dim=384)
            items = [(i,f'turn_{i}',f'reactor {i} status green sensor') for i in range(500)]
            with closing(VectorMemoryIndex(VectorDBConfig(db_path=path), cfg)) as idx:
                idx.add_many(items[:250])
            with closing(VectorMemoryIndex(VectorDBConfig(db_path=path, sqlite_compression=True), cfg)) as idx:
                idx.add_many(items[250:])
            raw_path = str(Path(folder)/'raw.db')
            with closing(VectorMemoryIndex(VectorDBConfig(db_path=raw_path), cfg)) as reference:
                reference.add_many(items)
            with closing(VectorMemoryIndex(VectorDBConfig(db_path=raw_path), cfg)) as reference:
                before = reference.search('reactor 12 status', 10)
            with closing(VectorMemoryIndex(VectorDBConfig(db_path=path), cfg)) as idx:
                self.assertEqual(idx.search('reactor 12 status', 10), before)
            # A sqlite3 connection context commits or rolls back; it does not close.
            with closing(sqlite3.connect(path)) as con:
                sizes = con.execute('SELECT length(vec) FROM vec_turns ORDER BY turn_id').fetchall()
            self.assertEqual(sizes[0][0], 1536)
            self.assertLess(sizes[-1][0], 1536)
            # Windows rejects deletion while a database handle remains open.
            Path(path).unlink()
            Path(raw_path).unlink()

    def test_failed_open_closes_connection(self):
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / 'invalid.db')
            cfg = EmbedderConfig(provider='hash_offline', dim=24)
            with closing(VectorMemoryIndex(VectorDBConfig(db_path=path), cfg)) as idx:
                idx.conn.execute('INSERT INTO vec_turns VALUES (?,?,?,?)', (1, 'source', 'invalid', b'NSZ1' + struct.pack('<I', 0xffffffff) + b'x'))
                idx.conn.commit()
            con = sqlite3.connect(path)
            try:
                with patch.object(vector_store.sqlite3, 'connect', return_value=con):
                    with self.assertRaisesRegex(ValueError, 'invalid compressed vector size'):
                        VectorMemoryIndex(VectorDBConfig(db_path=path), cfg)
                with self.assertRaises(sqlite3.ProgrammingError):
                    con.execute('SELECT 1')
                Path(path).unlink()
            finally:
                con.close()

    def test_public_facade(self):
        with tempfile.TemporaryDirectory() as folder:
            with NexusMemory(save_dir=folder,embed_provider='hash_offline',use_bpcn=False,vector_sqlite_compression=True) as mem:
                mem.ingest('reactor alpha green')
            with NexusMemory(save_dir=folder,embed_provider='hash_offline',use_bpcn=False) as mem:
                self.assertEqual(mem.stats()['vector_items'],1)

    def test_cached_hash_exact(self):
        import hashlib, re
        _token_hashes.cache_clear()
        texts=['Sensor alpha alpha 73',LEXICAL_FIXTURES['test_round2_6'],'x'*90,'','sensor alpha alpha 73']
        for dim in (3,384,1024):
            expected=[]
            for text in texts:
                v=[0.]*dim
                for tok in re.findall(r'[^\W_]+',text.casefold(),re.UNICODE):
                    for f in [f'w:{tok}']+[f'g:{tok[i:i+3]}' for i in range(max(1,len(tok)-2))]:
                        v[int.from_bytes(hashlib.blake2s(f.encode(),digest_size=4).digest(),'little')%dim]+=1.
                expected.append(vector_store._normalize_vec(v))
            self.assertEqual(vector_store.HashOfflineEmbedder(dim).embed(texts),expected)

if __name__ == '__main__': unittest.main()
