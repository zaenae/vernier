import pytest
from transformers import AutoTokenizer

import vernier


@pytest.fixture(scope="session")
def tok():
    return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct",
                                         revision="7ae557604adf67be50417f59c2c2f167def9a775")


@pytest.fixture(scope="session")
def vocab(tok):
    return vernier.vocab_from(tok)
