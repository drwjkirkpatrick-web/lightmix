"""Tiny char-level corpus for the toy language-model proof (Stage A, module 3).

The brief (notes/brief-A3.md §1) asks for an offline, deterministic,
real-structure corpus, preferring a port of spectral-silicon's tiny-LM
corpus for lineage comparability.  What spectral-silicon actually used is a
``1,405``-character inline Shakespeare excerpt (``TINY_CORPUS`` in
``spectral_silicon/model.py``, mirrored by ``data/tiny_shakespeare.txt``) at
char level with ``vocab = observed chars``.  That *approach* is ported here
verbatim — character-level tokenization, vocabulary from the observed
character set, deterministic sampling, next-token cross-entropy — but the
excerpt itself is far too small for the module-3 toy spec (it holds ~4
sequences of ``seq_len=256``, leaving no meaningful held-out val split), so
the default corpus assembles a few hundred KB of *real structured text* from
the local Python 3.10 standard-library source files: offline, deterministic
on this box, and genuinely structured (code).  The assembly is a pure
function of the fixed module list below + the local stdlib, and is truncated
at exactly ``target_bytes`` characters so every run sees byte-identical text.

Corpus layout
-------------
* ``TinyCharCorpus.text``      — the assembled corpus (str).
* train split                  — the first ``1 - val_fraction`` of the ids.
* val split                    — the held-out tail; disjoint from train by
  construction (a single cut point, no shuffling, so the val text was never
  seen in training batches).

Both splits expose:
* :meth:`TinyCharCorpus.get_batch` — random-offset crops, a deterministic
  function of the per-split seeded ``torch.Generator`` (same seed + same
  call order → same batches);
* :meth:`TinyCharCorpus.fixed_windows` — every non-overlapping ``seq_len``
  window of a split (the deterministic evaluation set: full coverage, no
  sampling, so loss numbers are exactly reproducible).

Porting credit: the tiny Shakespeare corpus, the build_vocab/encode/decode
conventions and the "corpus too small → raise" guard are ported from
``spectral-silicon/spectral_silicon/model.py`` (MIT, same author).
"""

from __future__ import annotations

import sysconfig
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

__all__ = [
    "TinyCharCorpus",
    "SPECTRAL_SILICON_TINY_CORPUS",
    "build_vocab",
    "encode",
    "decode",
]


# --------------------------------------------------------------------------- #
# spectral-silicon lineage corpus (ported verbatim — see module docstring)
# --------------------------------------------------------------------------- #
SPECTRAL_SILICON_TINY_CORPUS = (
    "To be, or not to be, that is the question:\n"
    "Whether 'tis nobler in the mind to suffer\n"
    "The slings and arrows of outrageous fortune,\n"
    "Or to take arms against a sea of troubles,\n"
    "And by opposing end them. To die—to sleep,\n"
    "No more; and by a sleep to say we end\n"
    "The heart-ache and the thousand natural shocks\n"
    "That flesh is heir to: 'tis a consummation\n"
    "Devoutly to be wish'd. To die, to sleep;\n"
    "To sleep, perchance to dream—ay, there's the rub:\n"
    "For in that sleep of death what dreams may come,\n"
    "When we have shuffled off this mortal coil,\n"
    "Must give us pause. There's the respect\n"
    "That makes calamity of so long a life.\n"
    "For who would bear the whips and scorns of time,\n"
    "The oppressor's wrong, the proud man's contumely,\n"
    "The pangs of despised love, the law's delay,\n"
    "The insolence of office and the spurns\n"
    "That patient merit of the unworthy takes,\n"
    "When he himself might his quietus make\n"
    "With a bare bodkin? Who would these fardels bear,\n"
    "To grunt and sweat under a weary life,\n"
    "But that the dread of something after death,\n"
    "The undiscover'd country, from whose bourn\n"
    "No traveller returns, puzzles the will,\n"
    "And makes us rather bear those ills we have\n"
    "Than fly to others that we know not of?\n"
)


# --------------------------------------------------------------------------- #
# Deterministic stdlib assembly (the default corpus)
# --------------------------------------------------------------------------- #
#: Ordered pure-Python stdlib modules (top-level ``.py`` files only) the
#: default corpus is assembled from, in this exact order, until
#: ``target_bytes`` characters have been collected.  All exist in the local
#: Python 3.10 stdlib; all are real structured source text.
STDLIB_MODULES: Tuple[str, ...] = (
    "argparse", "datetime", "difflib", "inspect", "ipaddress", "pathlib",
    "pickle", "platform", "pdb", "random", "shutil", "ssl", "statistics",
    "subprocess", "tarfile", "threading", "tokenize", "typing", "uuid",
    "warnings", "webbrowser", "zipfile", "ast", "calendar", "codecs",
    "contextlib", "dataclasses", "enum", "functools", "gettext", "heapq",
    "json", "mimetypes", "operator", "plistlib", "pprint", "queue", "re",
    "selectors", "shlex", "socket", "string", "textwrap", "traceback",
)

_CORPUS_SEPARATOR = "\n\n# ==== lightmix toy corpus: {name}.py ====\n\n"


def _stdlib_text(target_bytes: int) -> Tuple[str, List[str]]:
    """Assemble ``target_bytes`` chars of stdlib source, deterministically.

    Reads each module's ``.py`` file from the local stdlib directory
    (``sysconfig``) in :data:`STDLIB_MODULES` order, decoded as ASCII with
    non-ASCII bytes dropped (deterministic, keeps the vocab clean), joined
    with provenance separators, and truncated at exactly ``target_bytes``
    characters.  Returns ``(text, modules_used)``.
    """
    if target_bytes < 1:
        raise ValueError(f"target_bytes must be >= 1, got {target_bytes}")
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    parts: List[str] = []
    used: List[str] = []
    n = 0
    for name in STDLIB_MODULES:
        path = stdlib / f"{name}.py"
        if not path.is_file():
            continue
        body = path.read_bytes().decode("ascii", errors="ignore")
        chunk = _CORPUS_SEPARATOR.format(name=name) + body
        parts.append(chunk)
        used.append(name)
        n += len(chunk)
        if n >= target_bytes:
            break
    text = "".join(parts)
    if len(text) > target_bytes:
        text = text[:target_bytes]
    if not text:
        raise RuntimeError("no stdlib source files found for the toy corpus")
    return text, used


def build_vocab(text: str) -> Tuple[List[str], Dict[str, int], Dict[int, str]]:
    """Char-level vocabulary from the observed characters (sorted, stable).

    Ported from spectral-silicon ``model.build_vocab`` (MIT, same author).
    Returns ``(chars, stoi, itos)``.
    """
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    return chars, stoi, itos


def encode(text: str, stoi: Dict[str, int]) -> List[int]:
    """Encode ``text`` to a list of token ids (char level)."""
    return [stoi[c] for c in text]


def decode(ids, itos: Dict[int, str]) -> str:
    """Decode an iterable of token ids back to text."""
    return "".join(itos[int(i)] for i in ids)


# --------------------------------------------------------------------------- #
# The corpus object
# --------------------------------------------------------------------------- #
class TinyCharCorpus:
    """Char-level toy corpus with deterministic train/val splits and batching.

    Parameters
    ----------
    target_bytes : int, default 600_000
        Exact character count of the assembled corpus (default source).
    seed : int, default 2026
        Seed for the per-split batch-sampling generators.
    val_fraction : float, default 0.1
        Fraction of the corpus held out as the (disjoint, tail) val split.
    source : {"stdlib", "tiny-shakespeare"}, default "stdlib"
        Which corpus to build.  ``"tiny-shakespeare"`` is spectral-silicon's
        1,405-char excerpt (lineage / offline fallback); it ignores
        ``target_bytes``.
    """

    def __init__(
        self,
        target_bytes: int = 600_000,
        seed: int = 2026,
        val_fraction: float = 0.1,
        source: str = "stdlib",
    ) -> None:
        if source not in ("stdlib", "tiny-shakespeare"):
            raise ValueError(
                f"source must be 'stdlib' or 'tiny-shakespeare', got {source!r}"
            )
        if not (0.0 < val_fraction < 1.0):
            raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
        if source == "stdlib":
            self.text, self.modules_used = _stdlib_text(int(target_bytes))
        else:
            self.text, self.modules_used = SPECTRAL_SILICON_TINY_CORPUS, ["<shakespeare>"]

        self.source = source
        self.seed = int(seed)
        self.chars, self.stoi, self.itos = build_vocab(self.text)
        ids = torch.tensor(encode(self.text, self.stoi), dtype=torch.long)
        n_val = int(len(ids) * float(val_fraction))
        boundary = len(ids) - n_val
        # Train = head, val = held-out tail: disjoint by construction, and
        # torch.cat([train, val]) == the full id stream (asserted in tests).
        self.train_ids = ids[:boundary].clone()
        self.val_ids = ids[boundary:].clone()
        self.ids = ids
        # One deterministic generator per split so evaluating val never
        # perturbs train sampling (and vice versa).
        self._gen = {
            "train": torch.Generator().manual_seed(self.seed),
            "val": torch.Generator().manual_seed(self.seed + 1),
        }

    # ------------------------------------------------------------------ #
    # vocab plumbing
    # ------------------------------------------------------------------ #
    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> List[int]:
        return encode(text, self.stoi)

    def decode(self, ids) -> str:
        return decode(ids, self.itos)

    # ------------------------------------------------------------------ #
    # batching
    # ------------------------------------------------------------------ #
    def get_batch(
        self,
        batch_size: int,
        seq_len: int,
        split: str = "train",
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample random-offset crops: returns ``(x, y)`` ``(B, T)`` long.

        ``y`` is ``x`` shifted by one (the next-token targets).  Sampling is a
        deterministic function of the split's seeded generator (created in
        ``__init__``; pass an explicit ``generator`` to make the call
        self-contained).  Ported from spectral-silicon ``get_batches`` with
        the shift fixed (the original sampled x and y independently — a
        module-3 deviation, documented in the proof report).
        """
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")
        ids = self.train_ids if split == "train" else self.val_ids
        if len(ids) < seq_len + 1:
            raise ValueError(
                f"corpus too small for the requested batch/sequence "
                f"configuration (split '{split}' has {len(ids)} ids < "
                f"seq_len+1 = {seq_len + 1})"
            )
        g = generator if generator is not None else self._gen[split]
        ix = torch.randint(len(ids) - seq_len - 1, (batch_size,), generator=g)
        offs = torch.arange(seq_len + 1)
        windows = ids[ix.unsqueeze(1) + offs]  # (B, T+1)
        return windows[:, :-1].contiguous(), windows[:, 1:].contiguous()

    def fixed_windows(
        self, seq_len: int, split: str = "val"
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Every non-overlapping window of a split — the deterministic eval set.

        Returns ``(x, y)`` of shapes ``(n, T)`` with ``y`` the one-shifted
        targets and ``n = (len(ids) - 1) // seq_len``; window ``i`` covers
        positions ``[i*T, (i+1)*T]`` inclusive of the target.  Full coverage,
        no sampling: the evaluation metric is exactly reproducible.
        """
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")
        ids = self.train_ids if split == "train" else self.val_ids
        n = (len(ids) - 1) // seq_len
        if n < 1:
            raise ValueError(
                f"split '{split}' too small for seq_len={seq_len} "
                f"({len(ids)} ids)"
            )
        windows = ids[: n * seq_len + 1].unfold(0, seq_len + 1, seq_len)
        return windows[:, :-1].contiguous(), windows[:, 1:].contiguous()
