# Vernier: Structured Output You Can Check

Vernier makes a language model write valid JSON every time, then tells you which values to double-check.

Say you want to pull the total, date and seller out of an invoice. A model can return perfect JSON and still get the
total wrong. Nothing in the JSON tells you that. Vernier does two things about it:

1. **It keeps the JSON valid.** At each step it blocks any token that would break your schema.
2. **It scores each value.** A small second model gives every field a chance of being wrong, so you know where to look first.

![Demo page: a short invoice on the left, the extracted fields on the right, two of them marked](report/figures/demo.png)

There is a longer write-up in [report/vernier.pdf](report/vernier.pdf).

## What I found

I tested it with Qwen2.5-0.5B, a very small model, on 996 documents: short Wikipedia texts, receipts, and messages I generated.

**Forcing valid JSON did not make the answers worse.** Valid output went from 92.8% to 100%, and correct fields went from
60.8% to 62.9%.

**The checker beats the simple methods, but not by a lot.** The score below is AUROC: 0.5 is guessing and 1.0 is perfect.
"New schemas" are ones the checker never saw in training.

| method | new schemas | known schemas |
|---|---|---|
| ask the model if it is right | 0.500 | 0.630 |
| ask 5 times and compare | 0.754 | 0.767 |
| average token probability | 0.756 | 0.720 |
| lowest token probability | 0.765 | 0.739 |
| **Vernier's checker** | **0.795** | **0.916** |

**It also works on a bigger model.** On new schemas with Qwen2.5-1.5B it scored 0.844 without retraining, against 0.805
for the lowest token probability. On receipts, though, asking 5 times did better than the checker.

**One idea did not work.** I thought the amount of probability blocked at each step would be a good sign of a mistake. On new
public schemas it made no difference.

## Speed

Time on 861 schemas, one document each, on 4 cores of an Intel Xeon:

| engine | typical setup time | average time per token, setup included |
|---|---|---|
| Vernier | 0.70 ms | 25 µs |
| XGrammar 0.2.9 | 17.0 ms | 419 µs |
| llguidance 1.11.0 | 0.78 ms | 15 µs |

Vernier beats XGrammar here mostly because setup is quicker, so the gap shrinks if you reuse one schema many times.
llguidance is faster than both. Vernier handles 5,045 of the 9,542 schemas in JSONSchemaBench (52.9%), and it tells you why when it can't handle one.

## Try it

To see a saved example, open `demo/index.html` in a browser. Nothing to install.

To run it on your own text, you need Python 3.10 or newer and Rust. The first run downloads about 1 GB.

```
pip install -e .[dev,model]
python -m demo.serve
```

To use only the engine in your own code:

```python
import vernier

dfa = vernier.compile(schema, vernier.vocab_from(tokenizer, model.config.vocab_size))
```

`vernier/generate.py` shows how to use it while generating.

## Repeat the results

```
pip install -e .[dev]
pytest -q
make data
make tables
make tables MODEL=1.5b
```

This rebuilds every table and figure from the saved model answers. To generate the answers again (about 3.5 hours on 4 CPU cores):

```
python -m experiments.run --split test --job main
python -m experiments.run --split test --job other
python -m experiments.run --split test --job samples
python -m experiments.ask --split test
```

For the 1.5B model, add `--model 1.5b` to each, and `--every 3` to `main` and `samples`.
[experiments/PROTOCOL.md](experiments/PROTOCOL.md) lists what I decided before testing and what I changed later.

## What it can't do

- It can't warn you about a value the model left out, and it rarely catches a wrong true/false.
- It doesn't support `pattern`, recursive schemas, or a few other parts of JSON Schema.
- I only tested two small models from one family, on short texts.
- Answers had to match almost exactly, so "Western" instead of "Westerns" counts as wrong.

## Credits

- The layout of the token trie follows [llguidance](https://github.com/guidance-ai/llguidance). No code was copied.
- Data: [JSONSchemaBench](https://huggingface.co/datasets/epfl-dlab/JSONSchemaBench) (MIT),
  [SOB](https://huggingface.co/datasets/interfaze-ai/sob) (MIT) and [CORD](https://huggingface.co/datasets/naver-clova-ix/cord-v2) (CC BY 4.0).
- Models: [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). Speed comparison: [XGrammar](https://github.com/mlc-ai/xgrammar) and llguidance.
- Built with PyTorch, Transformers, scikit-learn, PyO3, maturin, matplotlib and Typst. The demo uses the Inter font (OFL).

The papers I used are in [report/related_work.md](report/related_work.md).
