#!/usr/bin/env python3
import argparse
import json
import os
import struct
import numpy as np
from tokenizers import Regex, Tokenizer, normalizers

MAGIC = 0x4D475344
VERSION = 1


def build_compressed_token_map(tokenizer_json_path: str) -> tuple[list[int], int]:
    tok = Tokenizer.from_file(tokenizer_json_path)
    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    vocab_size = tok.get_vocab_size(with_added_tokens=True)
    key_to_new: dict[str, int] = {}
    lookup = [0] * vocab_size
    for tid in range(vocab_size):
        text = tok.decode([tid], skip_special_tokens=False)
        if "\ufffd" in text:
            key = tok.id_to_token(tid)
        else:
            norm = normalizer.normalize_str(text)
            key = norm if norm else text
        nid = key_to_new.get(key)
        if nid is None:
            nid = len(key_to_new)
            key_to_new[key] = nid
        lookup[tid] = nid
    return lookup, len(key_to_new)


def compute_hash_multipliers(layer_ids: list[int], max_ngram: int, comp_vocab: int) -> list[list[int]]:
    max_long = np.iinfo(np.int64).max
    bound = max(1, (max_long // comp_vocab) // 2)
    rows = []
    for lid in layer_ids:
        gen = np.random.default_rng(10007 * lid)
        vals = gen.integers(low=0, high=bound, size=(max_ngram,), dtype=np.int64) * 2 + 1
        rows.append([int(v) for v in vals])
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    with open(os.path.join(args.model_dir, "config.json")) as f:
        cfg = json.load(f)
    tc = cfg.get("text_config", cfg)
    layer_ids = [int(x) for x in tc["engram_layer_ids"]]
    max_ngram = int(tc["engram_max_ngram_size"])
    expected_comp_vocab = int(tc["engram_compressed_vocab_size"])
    expected_vocab = int(tc["vocab_size"])

    lookup, comp_vocab = build_compressed_token_map(os.path.join(args.model_dir, "tokenizer.json"))
    if len(lookup) != expected_vocab:
        raise RuntimeError(f"vocab_size mismatch: got {len(lookup)}, expected {expected_vocab}")
    if comp_vocab != expected_comp_vocab:
        raise RuntimeError(f"compressed vocab mismatch: got {comp_vocab}, expected {expected_comp_vocab}")

    mults = compute_hash_multipliers(layer_ids, max_ngram, comp_vocab)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "wb") as f:
        f.write(struct.pack("<5I", MAGIC, VERSION, expected_vocab, comp_vocab, len(layer_ids)))
        for lid, mrow in zip(layer_ids, mults):
            f.write(struct.pack("<2I", lid, len(mrow)))
            f.write(struct.pack(f"<{len(mrow)}q", *mrow))
        f.write(struct.pack(f"<{len(lookup)}i", *lookup))

    print(f"wrote {args.output}: vocab={expected_vocab} comp_vocab={comp_vocab} layers={layer_ids}")


if __name__ == "__main__":
    main()
