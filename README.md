# Vernier: Constrained Decoding and Field-Level Error Detection for Structured LLM Output

Your LLM's JSON is valid. But is it right? Vernier shows you which values to double-check.

Say you ask a model to read an invoice and give you the seller, the date and the total. The JSON looks perfect, but the total
is wrong, and nothing tells you. Vernier helps in two ways:

- **The JSON is always valid.** While the model writes, Vernier blocks anything that would break your schema.
- **Every value gets a score.** A small checker says how likely each one is to be wrong, so you know where to look first.

![Demo page: a short invoice on the left, the extracted fields on the right, two of them marked](report/figures/demo.png)

## Try it

Open `demo/index.html` in your browser to see a saved example. There is nothing to install.

To use your own text, you need Python 3.10+ and Rust. The first run downloads about 1 GB.

```
pip install -e .[dev,model]
python -m demo.serve
```

## How well does it work?

I tested it on 996 documents with Qwen2.5-0.5B, a very small model.

- Valid JSON went from 92.8% to 100%, and the answers did not get worse.
- The checker beat all five simple methods I tried, like looking at how sure the model was or asking it five times. On new
  document formats the lead was small: 0.795 against 0.765 for the best of them, where 0.5 is guessing and 1 is perfect.
- On formats it had seen in training, it did much better: 0.916.

It is quick too. This is the average time per token on 861 schemas, setup included:

| engine | time |
|---|---|
| llguidance | 15 µs |
| **Vernier** | **25 µs** |
| XGrammar | 419 µs |

Most of the gap to XGrammar is setup time, so it shrinks if you use the same schema many times.

The [report](report/vernier.pdf) has the full story, including what didn't work.

## Use it in your code

```python
import vernier

dfa = vernier.compile(schema, vernier.vocab_from(tokenizer, model.config.vocab_size))
```

See `vernier/generate.py` for a full example. If your schema uses something Vernier doesn't support, it tells you what.

## Run the tests and get the same numbers

```
pip install -e .[dev]
pytest -q
make data
make tables
```

This uses the model answers I saved. [experiments/PROTOCOL.md](experiments/PROTOCOL.md) says how to generate them again, what I decided before
running the experiments, and what I changed later.

## Thanks to

- [llguidance](https://github.com/guidance-ai/llguidance), whose way of storing the vocabulary I followed (no code copied), and
  [XGrammar](https://github.com/mlc-ai/xgrammar)
- [JSONSchemaBench](https://huggingface.co/datasets/epfl-dlab/JSONSchemaBench) (MIT), [SOB](https://huggingface.co/datasets/interfaze-ai/sob) (MIT) and
  [CORD](https://huggingface.co/datasets/naver-clova-ix/cord-v2) (CC BY 4.0) for the data
- [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) for the models, and [Inter](https://rsms.me/inter/) (OFL) for the demo font

Related papers are listed in [report/related_work.md](report/related_work.md).
