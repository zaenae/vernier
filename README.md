# Vernier

Valid JSON can still be wrong. Vernier measures how wrong.

A language model can be forced to write JSON that fits a schema, by blocking every token that would break it. The result
always parses, but the values in it can still be wrong. This repo has:

- an engine that turns a JSON schema into token masks (Python and Rust),
- an experiment on whether the blocking itself costs accuracy,
- a detector that gives every field a chance of being wrong.

![Demo page: a short invoice on the left, the extracted fields on the right, two of them marked](report/figures/demo.png)

The full write-up is in [report/vernier.pdf](report/vernier.pdf).

## Results

Qwen2.5-0.5B-Instruct on 996 test documents: 600 short Wikipedia extracts with their own schemas (SOB), 96 receipts (CORD) and
300 synthetic messages. Intervals are 95%, from a bootstrap over documents. The test set was used once.

**Blocking does not hurt.** With the same prompt, it raises field accuracy from 60.8% to 62.9% (+2.1 points, 0.8 to 3.4). The gain seems to come from
the 7% of answers that were not valid without it. Leaving the schema out of the prompt costs 8.9 points.

**Wrong fields can be found, but only somewhat better than with token probability.** AUROC, where 0.5 is guessing:

| method | schemas not seen in training | schemas seen in training |
|---|---|---|
| asking the model | 0.500 | 0.630 |
| agreement of 5 samples | 0.754 | 0.767 |
| mean token probability | 0.756 | 0.720 |
| lowest token probability | 0.765 | 0.739 |
| **detector (boosted trees)** | **0.795** | **0.916** |

The gain over the best baseline on unseen schemas is 0.030 (0.021 to 0.040).

**The new feature did not do much.** I expected the probability removed by the mask to be a useful sign. It adds 0.007 on unseen
schemas, and all of that comes from synthetic schemas I wrote myself. On unseen public schemas it adds nothing. On receipts it helps
with the 0.5B model (0.043) and hurts with the 1.5B model (0.034).

**It also works on a model it was not trained on.** I ran Qwen2.5-1.5B-Instruct on 332 of the test documents and used the same detector. On unseen schemas it
scores 0.844, against 0.805 for the lowest token probability (+0.039, 0.018 to 0.061). On receipts most of its advantage is gone (0.754, and agreement of 5
samples gets 0.803). Blocking made no clear difference to this model's accuracy (+0.9 points, -0.6 to 2.4).

**The engine** supports 5,045 of the 9,542 schemas in JSONSchemaBench (52.9%). On 861 schemas (135,384 tokens) that all three engines accept, one document each, 4 cores
of an Intel Xeon:

| | compile, median | compile, p99 | mask, median | mean per token, compiling included |
|---|---|---|---|---|
| Vernier | 0.70 ms | 43 ms | 0.09 µs | 25 µs |
| XGrammar 0.2.9 | 17.0 ms | 1915 ms | 1.05 µs | 419 µs |
| llguidance 1.11.0 | 0.78 ms | 6.5 ms | 3.18 µs | 15 µs |

Vernier's median mask is that low because most states come up again and are cached.

## Run it

Needs Python 3.10 or newer and a Rust toolchain.

```
pip install -e .[dev]
pytest -q
```

The demo page works without a model: open `demo/index.html` for a saved example. To try your own text (downloads about 1 GB):

```
pip install -e .[dev,model]
python -m demo.serve
```

To rebuild the tables and figures from the saved answers:

```
make data
make tables
make tables MODEL=1.5b
```

`make data` downloads SOB and CORD and builds the splits. To write the answers again, run `python -m experiments.run --split test --job main`
(then `other` and `samples`) and `python -m experiments.ask --split test`. That took about 3.5 hours on 4 CPU cores. For the
1.5B model, add `--model 1.5b` to each, and `--every 3` to the first one and `samples`.
[experiments/PROTOCOL.md](experiments/PROTOCOL.md) says what was decided when, and every change since.

Using the engine on its own:

```python
import vernier

dfa = vernier.compile(schema, vernier.vocab_from(tokenizer, model.config.vocab_size))
```

`vernier/generate.py` shows the decoding loop.

## Limits

- Two small models of one family, short texts, one machine.
- The scorer uses exact match after light cleaning, so "Western" for "Westerns" counts as wrong.
- The detector cannot flag a value the model left out, and it rarely flags a wrong true or false.
- Objects are always written with the declared keys, in order.

## Not done

- **The corrector.** The plan was to train a small model to win back the accuracy lost to blocking. Nothing was lost, so there was nothing to win back.
- `pattern`, recursive schemas, objects with no declared keys, `oneOf` branches that may overlap, and values of any type. The engine refuses these and says why.
- Larger models, GPU runs and long documents.

## Credits

- [llguidance](https://github.com/guidance-ai/llguidance) for the flat token trie layout, which my Rust code follows. No code was copied.
- [XGrammar](https://github.com/mlc-ai/xgrammar) and llguidance as comparisons.
- [JSONSchemaBench](https://huggingface.co/datasets/epfl-dlab/JSONSchemaBench) (MIT), [SOB](https://huggingface.co/datasets/interfaze-ai/sob) (MIT) and
  [CORD](https://huggingface.co/datasets/naver-clova-ix/cord-v2) (CC BY 4.0) for data.
- [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) for the models.
- PyTorch, Transformers, scikit-learn, PyO3, maturin and matplotlib. The report is built with Typst, and the demo page uses the Inter font (OFL).

Papers are listed in [report/related_work.md](report/related_work.md).
