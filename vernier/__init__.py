import json

from ._core import Dfa, Vocab
from .nfa import TooLarge
from .schema import Unsupported, build

__all__ = ["TooLarge", "Unsupported", "Vocab", "compile", "vocab_from"]


def compile(schema, vocab, sep=(", ", ": "), indent=None, limit=200_000):
    """Turn a JSON schema into a state machine over the vocabulary. Raises Unsupported or TooLarge.

    sep and indent fix the layout and mean what they mean in json.dumps.
    """
    if isinstance(schema, str):
        schema = json.loads(schema)
    nfa, end = build(schema, sep, indent, limit)
    return Dfa(vocab, nfa.n, nfa.eps, nfa.edges, 0, end, limit)


def byte_table():
    """The printable stand-ins GPT-2 style tokenizers use for raw bytes."""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    table = {chr(b): b for b in keep}
    rest = [b for b in range(256) if b not in keep]
    table.update({chr(256 + i): b for i, b in enumerate(rest)})
    return table


def vocab_from(tokenizer, size=None):
    """Vocabulary of a byte-level BPE tokenizer. size is the width of the model's logits."""
    table = byte_table()
    special = set(tokenizer.all_special_tokens) | set(tokenizer.get_added_vocab())
    toks = [b""] * (size or len(tokenizer))
    for text, i in tokenizer.get_vocab().items():
        if text not in special:
            toks[i] = bytes(table[c] for c in text)
    return Vocab(toks, tokenizer.eos_token_id)
