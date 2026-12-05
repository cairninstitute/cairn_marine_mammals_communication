#!/usr/bin/env python3
"""Export tokenized whale audio to the Megatron indexed (.bin/.idx) format.

Part of the opt-in Megatron/Nemotron training track (see
docs/rfcs/megatron-nemotron-track-rfc.md). This is the only piece of that track
that runs on CPU with no framework installed except megatron-core, and it is
intentionally standalone: it does not touch the custom model, trainer, or the
DDP path in src/training/distributed.py.

It reuses ``AudioTokenDataset`` so the exported tokens are, by construction,
identical to what the custom trainer sees for the same files: 9-codebook
interleaving with per-codebook +1024 offsets, SEP / gap boundary tokens,
detector-score filtering, and adjacency-aware concatenation. The one deliberate
difference is windowing: ``AudioTokenDataset`` emits 50%-overlapping sliding
windows, while Megatron's GPTDataset packs *documents* into non-overlapping
sequences itself. We therefore emit one Megatron document per concat-group (or
per file in non-concat mode) as the full token stream, and let GPTDataset do the
packing. Dropping the overlap matches the parallelization RFC's own recommendation.

Usage:
    python scripts/export_megatron_dataset.py configs/megatron/<config>.yaml \
        --output-prefix data/megatron/sanctsound_humpback_dac_9cb

Produces <output-prefix>.bin and <output-prefix>.idx.
"""

import argparse
from pathlib import Path

import numpy as np
import yaml

from src.data.dataset import AudioTokenDataset


def build_dataset_from_config(cfg: dict) -> AudioTokenDataset:
    """Construct an AudioTokenDataset from a YAML ``data`` section.

    Mirrors the keyword wiring in scripts/train.py so the export reads data the
    same way training does. Augmentation is always off for export.
    """
    data = cfg["data"]
    if data.get("dataset_type") != "audio":
        raise ValueError(
            "Megatron export only supports dataset_type: audio "
            f"(got {data.get('dataset_type')!r})"
        )
    return AudioTokenDataset(
        data["token_dir"],
        max_seq_len=data.get("max_seq_len", 512),
        vocab_size=cfg["model"]["vocab_size"],
        augment=False,
        concat=data.get("concat", False),
        sep_token=data.get("sep_token", None),
        sep_gap_token=data.get("sep_gap_token", None),
        adjacency_file=data.get("adjacency_file", None),
        codebook_index=data.get("codebook_index", None),
        interleave_codebooks=data.get("interleave_codebooks", None),
        score_file=data.get("score_file", None),
        min_detector_score=data.get("min_detector_score", None),
    )


def iter_documents(ds: AudioTokenDataset):
    """Yield one full token stream (np.ndarray) per document.

    A document is a concat-group in concat mode (a source prefix's chunks joined
    by SEP / gap tokens) or a single file otherwise. This is the full stream, not
    a sliding window.
    """
    if ds.concat and ds.sep_token is not None:
        for gi, group in enumerate(ds._groups):
            yield ds._load_concat_window(gi, 0, group.total_length)
    else:
        for fi in range(len(ds._file_list)):
            _, n_tokens = ds._file_list[fi]
            yield ds._load_simple_window(fi, 0, n_tokens)


def export(ds: AudioTokenDataset, output_prefix: str, vocab_size: int) -> dict:
    """Write <output_prefix>.bin/.idx. Returns summary stats."""
    # Imported lazily so this module stays importable/testable without
    # megatron-core installed (the rest of the track has heavy deps).
    import torch
    from megatron.core.datasets.indexed_dataset import DType, IndexedDatasetBuilder

    out = Path(output_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    bin_path = str(out.with_suffix(".bin"))
    idx_path = str(out.with_suffix(".idx"))

    dtype = DType.optimal_dtype(vocab_size)  # uint16 for our 9219-token vocab
    builder = IndexedDatasetBuilder(bin_path, dtype=dtype)

    n_docs = 0
    n_tokens = 0
    max_token = -1
    for doc in iter_documents(ds):
        if doc.size == 0:
            continue
        # Bounds check: everything must fit the chosen index dtype and the vocab.
        doc_max = int(doc.max())
        if doc_max >= vocab_size:
            raise ValueError(
                f"token {doc_max} >= vocab_size {vocab_size}; check interleave/offset config"
            )
        max_token = max(max_token, doc_max)
        tensor = torch.from_numpy(np.ascontiguousarray(doc, dtype=np.int64))
        builder.add_item(tensor)
        builder.end_document()
        n_docs += 1
        n_tokens += int(doc.size)

    builder.finalize(idx_path)
    return {
        "documents": n_docs,
        "tokens": n_tokens,
        "max_token": max_token,
        "dtype": getattr(dtype, "__name__", str(dtype)),
        "bin_path": bin_path,
        "idx_path": idx_path,
    }


def main():
    parser = argparse.ArgumentParser(description="Export whale tokens to Megatron .bin/.idx")
    parser.add_argument("config", type=str, help="Path to a YAML config with a data section")
    parser.add_argument(
        "--output-prefix",
        type=str,
        required=True,
        help="Output path prefix; writes <prefix>.bin and <prefix>.idx",
    )
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    print(f"Config: {args.config}")
    print("=== Building dataset index ===")
    ds = build_dataset_from_config(cfg)

    print("=== Writing Megatron indexed dataset ===")
    stats = export(ds, args.output_prefix, cfg["model"]["vocab_size"])
    print(
        f"Wrote {stats['documents']:,} documents / {stats['tokens']:,} tokens "
        f"(max token {stats['max_token']}, dtype {stats['dtype']})"
    )
    print(f"  {stats['bin_path']}")
    print(f"  {stats['idx_path']}")


if __name__ == "__main__":
    main()
