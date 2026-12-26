"""Narrow GLM4/llama3-style BPE chat tokenizer for the Maya-S24 CPU smoke test."""
import hashlib
from pathlib import Path
import re
import struct
import sys

from jinja2.sandbox import ImmutableSandboxedEnvironment

sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from pack_gguf_iq import GGUFReaderFast

_SPECIAL_TYPES = {2, 3, 4}
_MAX_USER_TEXT = 4096
_USER_PUNCTUATION = ".,!?;:'\"()-"
_USER_CHARS = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz " + _USER_PUNCTUATION
)
# Reference GLM4/llama3-style splitter (llama.cpp unicode rules) on the
# restricted ASCII input accepted by encode_user, plus ASCII template text.
_PRETOKENIZE = re.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\nA-Za-z0-9]?[A-Za-z]+"
    r"|[0-9]{1,3}"
    r"| ?[^\sA-Za-z0-9]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
_EXPECTED_PRETOKENIZER = "glm4"


def _pretokenize(text):
    return _PRETOKENIZE.findall(text)


def validate_user_text(text):
    """Validate one ASCII English paragraph using words, spaces, and basic punctuation."""
    if (not isinstance(text, str) or not text or len(text) > _MAX_USER_TEXT
            or not text.isascii()):
        raise ValueError("encode_user expects an ASCII English paragraph")
    if any(char not in _USER_CHARS for char in text):
        raise ValueError("encode_user allows only ASCII words, spaces, and basic punctuation")
    if not any(char.isalpha() for char in text):
        raise ValueError("encode_user expects at least one ASCII word")
    if text[0] == " " or text[-1] == " ":
        raise ValueError("encode_user rejects leading or trailing spaces")
    return text


def _byte_encoder():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def _read_tokenizer_metadata(path):
    reader = GGUFReaderFast(path)
    try:
        mm = reader.mm
        if mm[:4] != b"GGUF":
            raise ValueError(f"not a GGUF file: {path}")
        version, _, n_kv = struct.unpack_from("<IQQ", mm, 4)
        if version != 3:
            raise ValueError(f"unsupported GGUF version {version} in {path}")
        wanted = {
            "tokenizer.ggml.pre",
            "tokenizer.ggml.tokens",
            "tokenizer.ggml.merges",
            "tokenizer.ggml.token_type",
            "tokenizer.chat_template",
        }
        found = {}
        offset = 24
        for _ in range(n_kv):
            key, offset = reader._read_str(offset)
            value_type = struct.unpack_from("<I", mm, offset)[0]
            offset += 4
            if key in wanted:
                value, offset = reader._read_val(offset, value_type, store=True)
                found[key] = value
            else:
                _, offset = reader._read_val(offset, value_type, store=False)
        return found
    finally:
        reader.close()


class S24ChatTokenizer:
    """Tokenizer limited to ASCII English user paragraphs and low effort."""

    def __init__(self, path_first_gguf):
        meta = _read_tokenizer_metadata(path_first_gguf)
        if meta.get("tokenizer.ggml.pre") != _EXPECTED_PRETOKENIZER:
            raise ValueError("unexpected S24 pretokenizer metadata")
        tokens = meta.get("tokenizer.ggml.tokens")
        merges = meta.get("tokenizer.ggml.merges")
        template = meta.get("tokenizer.chat_template")
        if not isinstance(tokens, list) or not tokens:
            raise ValueError("missing tokenizer.ggml.tokens metadata")
        if not all(isinstance(token, str) for token in tokens):
            raise ValueError("invalid tokenizer.ggml.tokens metadata")
        if not isinstance(merges, list) or not all(isinstance(m, str) for m in merges):
            raise ValueError("missing tokenizer.ggml.merges metadata")
        if not isinstance(template, str):
            raise ValueError("missing tokenizer.chat_template metadata")

        # Only evaluate the known S24 chat template from the pinned revision.
        expected = "a4fddbbf0b432101a296c17094f8bc5a2b0d30713b5b5cd92f86be78511aa724"
        if len(tokens) != 154880 or hashlib.sha256(template.encode()).hexdigest() != expected:
            raise ValueError("unexpected S24 vocabulary size or template")
        self._tokens = tokens
        self._token_to_id = {}
        for token_id, token in enumerate(tokens):
            self._token_to_id.setdefault(token, token_id)

        token_types = meta.get("tokenizer.ggml.token_type")
        if not isinstance(token_types, list) or len(token_types) != len(tokens):
            raise ValueError("invalid tokenizer.ggml.token_type metadata")
        special_ids = {i for i, kind in enumerate(token_types) if kind in _SPECIAL_TYPES}
        self._special_ids = special_ids
        self._special_strings = {
            tokens[token_id] for token_id in special_ids
        }
        special_tokens = sorted(self._special_strings, key=len, reverse=True)
        self._special_re = (
            re.compile("(" + "|".join(re.escape(t) for t in special_tokens) + ")")
            if special_tokens
            else None
        )

        self._byte_enc = _byte_encoder()
        self._byte_dec = {char: byte for byte, char in self._byte_enc.items()}
        self._merge_ranks = {}
        for rank, merge in enumerate(merges):
            parts = merge.split(" ", 1)
            if len(parts) != 2:
                raise ValueError(f"invalid GPT-2 merge entry: {merge!r}")
            self._merge_ranks[(parts[0], parts[1])] = rank
        self._piece_cache = {}

        env = ImmutableSandboxedEnvironment(
            trim_blocks=True,
            lstrip_blocks=True,
            extensions=["jinja2.ext.loopcontrols"],
        )
        self._template = env.from_string(template)

    def convert_tokens_to_ids(self, token):
        return self._token_to_id.get(token)

    def decode(self, ids, skip_special_tokens=False):
        out = bytearray()
        for token_id in ids:
            if token_id < 0 or token_id >= len(self._tokens):
                raise ValueError(f"invalid token id: {token_id!r}")
            if skip_special_tokens and token_id in self._special_ids:
                continue
            token = self._tokens[token_id]
            if token_id in self._special_ids:
                out.extend(token.encode("utf-8"))
            else:
                out.extend(bytes(self._byte_dec[char] for char in token))
        return bytes(out).decode("utf-8", errors="replace")

    def encode_user(self, text, reasoning_effort="low"):
        if reasoning_effort != "low":
            raise ValueError("only reasoning_effort='low' is supported")
        if isinstance(text, str) and self._special_re and self._special_re.search(text):
            raise ValueError("encode_user rejects special tokens")
        validate_user_text(text)
        rendered = self._template.render(
            messages=[{"role": "user", "content": text}],
            reasoning_effort="low",
            add_generation_prompt=True,
        )
        return self._tokenize(rendered)

    def _tokenize(self, text):
        ids = []
        parts = self._special_re.split(text) if self._special_re else [text]
        for part in parts:
            if not part:
                continue
            if part in self._special_strings:
                ids.append(self._token_to_id[part])
                continue
            for piece in _pretokenize(part):
                ids.extend(self._encode_piece(piece))
        return ids

    def _encode_piece(self, piece):
        cached = self._piece_cache.get(piece)
        if cached is not None:
            return cached
        symbols = tuple(
            "".join(self._byte_enc[byte] for byte in piece.encode("utf-8"))
        )
        while len(symbols) > 1:
            best_pair = None
            best_rank = None
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                rank = self._merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            first, second = best_pair
            merged = []
            i = 0
            while i < len(symbols):
                if (
                    i < len(symbols) - 1
                    and symbols[i] == first
                    and symbols[i + 1] == second
                ):
                    merged.append(first + second)
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = tuple(merged)
        try:
            result = tuple(self._token_to_id[symbol] for symbol in symbols)
        except KeyError as exc:
            raise ValueError(f"GPT-2 symbol not in vocabulary: {exc.args[0]!r}") from exc
        self._piece_cache[piece] = result
        return result
