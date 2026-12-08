"""Compare the pinned Phi tokenizer with mtc-inc-bpe 0.9.2 on complete texts.

Build with cargo build --release --manifest-path phi_bpe_rust/Cargo.toml.
Create properized_path from tokenizer_path with the author's tools/properize.py
at commit 6fcbe980ebb77c0e840169eefe9a368fae547bab.
"""
from array import array
import ctypes as ct
import hashlib
import json
from pathlib import Path
import weakref

from tokenizers import Tokenizer

PHI_SHA256 = "3cb815b904d82b82b25dcd90edd00e71a5ee5443472ad611bcb84f1339300647"
PROPERIZED_SHA256 = "58b3878854d4327653c494dc879d751a1fc9f864ab4d06286f6dbe2674e35b34"

U32 = ct.c_uint32
U32_PTR = ct.POINTER(U32)


def read_verified(path, digest):
    contents = Path(path).read_bytes()
    if hashlib.sha256(contents).hexdigest() != digest:
        raise ValueError(f"Unexpected tokenizer file: {path}")
    return json.loads(contents)


def u32_buffer(values):
    values = array("I", values)
    if values.itemsize != 4:
        raise ValueError("Requires 32-bit unsigned int")
    return (U32 * len(values)).from_buffer(values)


class PhiIncremental:
    def __init__(self, tokenizer_path, library_path, properized_path):
        original = read_verified(tokenizer_path, PHI_SHA256)
        proper = read_verified(properized_path, PROPERIZED_SHA256)
        model = proper["model"]
        vocab = model["vocab"]
        added = original["added_tokens"]

        pieces = {idx: piece for piece, idx in vocab.items()}
        for special in added:
            pieces[special["id"]] = special["content"]
        # Both the regular and added vocabularies have contiguous IDs here.
        serialized = "\0".join(pieces[i] for i in range(len(pieces))).encode("utf-8")
        rules = u32_buffer(vocab[piece] for pair in model["merges"] for piece in pair)
        special_specs = u32_buffer(v for a in added for v in (a["id"], int(a["rstrip"])))

        original["model"]["merges"] = []
        self._atomizer = Tokenizer.from_str(json.dumps(original, ensure_ascii=False))
        lib = self._lib = ct.CDLL(str(library_path))
        lib.phi_create.argtypes = [ct.c_char_p, ct.c_size_t, U32_PTR, ct.c_size_t, U32_PTR, ct.c_size_t]
        lib.phi_create.restype = ct.c_void_p
        lib.phi_free.argtypes = [ct.c_void_p]
        lib.phi_free.restype = None
        args = [ct.c_size_t, ct.c_bool, U32_PTR, ct.c_size_t]
        lib.phi_merge.argtypes = [ct.c_void_p, U32_PTR, *args]
        lib.phi_encode.argtypes = [ct.c_void_p, ct.c_char_p, *args]
        lib.phi_merge.restype = lib.phi_encode.restype = ct.c_ssize_t
        self._handle = lib.phi_create(serialized, len(serialized), rules, len(rules) // 2,
                                      special_specs, len(added))
        if not self._handle:
            raise ValueError("Could not initialize the author's incremental BPE tokenizer")
        self._cleanup = weakref.finalize(self, lib.phi_free, self._handle)

    def atomize(self, text):
        """Original HF input pipeline with its BPE merges disabled."""
        return self._atomizer.encode(text, add_special_tokens=False).ids

    def _merge(self, atoms, heap):
        src = u32_buffer(atoms)
        output = (U32 * len(src))()
        n = self._lib.phi_merge(self._handle, src, len(src), heap, output, len(output))
        if n < 0:
            raise ValueError("Invalid merge output")
        return output[:n]

    def merge(self, atoms):
        return self._merge(atoms, False)

    def merge_heap(self, atoms):
        return self._merge(atoms, True)

    def encode(self, text):
        return self.merge(self.atomize(text))

    def encode_batch_fast(self, texts):
        """HF's no-offset batch atomizer followed by one incremental merge per row."""
        encodings = self._atomizer.encode_batch_fast(texts, add_special_tokens=False)
        return [self.merge(item.ids) for item in encodings]

    def _encode_native(self, text, heap):
        raw = text.encode("utf-8")
        # Each ordinary span adds at most one boundary marker. UTF-8 byte
        # fallback produces at most one token per input byte.
        output = (U32 * (2 * len(raw) + 1))()
        n = self._lib.phi_encode(self._handle, raw, len(raw), heap, output, len(output))
        if n < 0:
            raise ValueError("Invalid native encoding")
        return output[:n]

    def encode_native(self, text):
        """Phi ID-only Rust input processing and the author's incremental BPE."""
        return self._encode_native(text, False)

    def encode_native_heap(self, text):
        """Same ID-only input processing and the author's heap-based BPE."""
        return self._encode_native(text, True)
