"""Offline tokenizer metadata/pretokenizer contract tests (no model files)."""
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import s24_chat
from test_pack_gguf_iq_multishard import enc_kv


def write_metadata_gguf(path: Path, pre: str) -> None:
    kvs = [("tokenizer.ggml.pre", 8, pre)]
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, 0, len(kvs)))
    for key, vt, val in kvs:
        header.extend(enc_kv(key, vt, val))
    path.write_bytes(bytes(header) + bytes(256))


class S24ChatTokenizerTests(unittest.TestCase):
    def test_read_tokenizer_metadata_reads_pretokenizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metadata.gguf"
            write_metadata_gguf(path, "glm4")
            self.assertEqual(s24_chat._read_tokenizer_metadata(path), {
                "tokenizer.ggml.pre": "glm4",
            })

    def test_pretokenizer_identity_rejects_wrong_or_missing_pre(self):
        for meta in ({}, {"tokenizer.ggml.pre": "gpt2"},
                     {"tokenizer.ggml.pre": "llama3"}):
            with self.subTest(meta=meta), patch.object(
                    s24_chat, "_read_tokenizer_metadata", return_value=meta):
                with self.assertRaisesRegex(ValueError, "pretokenizer metadata"):
                    s24_chat.S24ChatTokenizer("unused.gguf")
        with patch.object(s24_chat, "_read_tokenizer_metadata",
                          return_value={"tokenizer.ggml.pre": "glm4"}):
            with self.assertRaisesRegex(ValueError, "missing tokenizer.ggml.tokens"):
                s24_chat.S24ChatTokenizer("unused.gguf")

    def test_reference_pretokenizer_pieces_and_ids(self):
        self.assertEqual(s24_chat._pretokenize("IT'S"), ["IT", "'S"])
        self.assertEqual(s24_chat._pretokenize("Hello-world"), ["Hello", "-world"])
        self.assertEqual(s24_chat._pretokenize("Hi"), ["Hi"])
        # Exercise the real byte-level BPE merge path with a tiny deterministic
        # vocabulary: the splitter must produce the reference pieces/IDs.
        tok = s24_chat.S24ChatTokenizer.__new__(s24_chat.S24ChatTokenizer)
        tok._special_re = None
        tok._special_strings = set()
        tok._byte_enc = s24_chat._byte_encoder()
        tok._piece_cache = {}
        tok._token_to_id = {
            "IT": 100, "'S": 101, "Hello": 102, "-world": 103, "Hi": 104,
        }
        merges = [
            ("H", "e"), ("He", "l"), ("Hel", "l"), ("Hell", "o"),
            ("H", "i"), ("-", "w"), ("-w", "o"), ("-wo", "r"),
            ("-wor", "l"), ("-worl", "d"), ("I", "T"), ("'", "S"),
        ]
        tok._merge_ranks = {}
        for rank, (a, b) in enumerate(merges):
            tok._merge_ranks[(a, b)] = rank
        self.assertEqual(tok._tokenize("IT'S"), [100, 101])
        self.assertEqual(tok._tokenize("Hello-world"), [102, 103])
        self.assertEqual(tok._tokenize("Hi"), [104])
        # Regression control: GPT-2 splitter would have emitted three pieces here.
        self.assertNotEqual(s24_chat._pretokenize("IT'S"), ["IT", "'", "S"])
        self.assertNotEqual(s24_chat._pretokenize("Hello-world"), ["Hello", "-", "world"])


if __name__ == "__main__":
    unittest.main()
