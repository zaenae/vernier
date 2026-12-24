# Protocol

Written before any model output was scored. Changes go in the log at the bottom with a reason.

## Models

Qwen2.5-0.5B-Instruct is the main model and Qwen2.5-1.5B-Instruct is the second. Both run in bfloat16 on CPU with
greedy decoding unless stated. Revisions are in `experiments/config.py`.

## Data

| set | source | train | validation | test |
|---|---|---|---|---|
| SOB | public, MIT | 1200 | 200 | 600 |
| CORD | public, CC BY 4.0 | 500 | 100 | 100 |
| synthetic | generated here | 400 | 100 | 300 |

SOB records come from the text configuration, limited to 1400 prompt tokens and to schemas the engine supports. The
published splits overlap, so I pool them, group records that share a source id, context, question or schema, and
split by group. Every SOB test schema is therefore unseen. CORD has one schema, seen in training. The synthetic set has
eight schemas, two of which appear only in test. Synthetic results are always reported separately and labelled.

## Scoring

A field is a leaf of the gold JSON, addressed by path, with array items matched by index. Strings are compared after
NFKC, lower case, collapsed spaces and stripped outer punctuation. Numbers are compared as numbers. CORD amounts are
strings and are compared by their digits. Gold strings over 60 characters are not scored, because exact match says
nothing useful about them. If the output cannot be parsed, all its fields are wrong.

Reported separately: schema validity, field accuracy (right fields over gold fields, pooled), and whole-document
accuracy (every scored field right).

## RQ1: does blocking hurt?

Six arms, 512 new tokens each, on the same documents.

- `lines`: the schema is given, the answer is asked for as `path = value` lines, then parsed.
- `prompted`: the schema and the JSON format are described, no mask.
- `masked`: the same prompt as `prompted`, with the mask, all on one line.
- `masked_indent`: the same again, with the mask set to two-space indentation.
- `masked_bare`: only field names are given, with no mention of JSON, with the mask.
- `reason`: up to 128 tokens of free reasoning, then the mask. Both parts count towards the 512.

Main metric: difference in field accuracy, `masked` minus `prompted`. This is the only pair where the mask is the only
change. The Constraint Tax predicts a clear loss. Nguyen et al. predict no loss here, and a loss
for `masked_bare`.

"Blocking hurts" is wrong if the interval for `masked` minus `prompted` lies above -2 points. "Blocking is harmless when
prompts match" is wrong if the interval lies below 0.

**Decision rule.** On the validation set, if `masked` loses less than 2 points of field accuracy to `prompted`, pooled over
the three sets, the corrector is skipped and the time goes to RQ3.

## RQ3: finding wrong fields

One row per scored field of the `masked` output, labelled wrong or right. Trained on train documents, tuned on validation.

Main metric: AUROC on fields from schemas not seen in training (SOB test and the two held-out synthetic schemas).
Also AUPRC, expected calibration error with 10 equal-count bins, and the share of errors in the 10% most doubtful fields.

Baselines: mean token probability, minimum token probability, agreement over 5 samples at temperature 0.7, and the
model's probability of "Yes" when asked if the field is right.

Models: logistic regression and gradient boosting, three seeds each. The one with the better validation AUROC is the
detector.

The claim is wrong if the interval for detector AUROC minus the best baseline's AUROC includes 0. The best baseline is
picked on validation. Ablations drop one feature group at a time. The blocked-probability group is the one I
make a claim about.

## RQ2: the corrector

Only if the decision rule asks for it. Main metric: field accuracy won back over `masked` on unseen schemas, against plain
masking and a reimplementation of SHIM. Wrong if the interval includes 0.

## Statistics

95% intervals from 10,000 paired bootstrap resamples over documents. Holm correction across the main tests of RQ1, RQ2 and
RQ3. Everything else is exploratory and called that.

The test set is generated and scored once, after the code and the detector are fixed.

**Sample size.** If the per-document difference has a standard deviation of 0.2, 1000 documents give an
interval of about ±1.2 points and 80% power for a loss of 1.8 points. The 0.2 is a guess, to be checked on validation. The
timing pilot (0.5B, batch of 8, 4 cores) gave about 1500 prompt tokens/s and 100 new tokens/s, so roughly 10 seconds
per document for all five arms and 3 hours for the test set.

## Log

Before any answer was scored:

- Added `masked_indent` and took the layout out of the prompt. On eight train documents, the model wrote indented JSON
  even when told to use one line, so a one-line mask changes the layout as well as blocking tokens. `masked` stays the main arm, because
  one line is what engines produce by default.
- `lines` answers that turn out to be JSON are parsed as JSON.
- A gold field that is null counts as right if the answer leaves the key out.
- CORD ends up with 96 validation and 96 test receipts after dropping repeats and records with two labels for a field.
- SOB keeps about one record in five, almost all lost to the 1400-token limit, so it leans towards shorter texts.
- Batches of 16 documents instead of 8.

After scoring validation (0.5B, 396 documents):

- `masked` minus `prompted` is +2.8 points of field accuracy (95% interval +0.9 to +4.9). The rule says skip the corrector
  below a 2-point loss, and there is a gain, so RQ2 is not attempted.
- The per-document standard deviation of that difference is 0.15, under the 0.2 assumed, so the test size stays at 996 documents.
- The CORD and `lines` numbers looked low, so a sample of the failures was checked. They are model errors, not scoring errors,
  and the scorer was not changed.

After the first look at the detector on validation, before generating any test answers:

- **The main RQ3 metric changed.** Three of 200 unseen-schema answers got stuck repeating list items. They supplied a
  quarter of the fields, all wrong, and lifted the detector from 0.82 to 0.89 AUROC. On receipts the item number
  alone scored 0.80. The main metric now covers only answers that finished within the budget, and only fields that exist in the
  gold answer. This lowers the detector's score. The first version is kept in `results/rq3-0.5b-val-first-metric.json`, and
  "every field" rows are still reported.
- Item number was added as a fifth baseline.
- Tuning now uses unseen-schema validation fields, and whether to train on every field or only on the kind above is tuned too.
  The choice was boosted trees, rate 0.1, 16 leaves, trained on the kind above. The best baseline is minimum probability.
  Validation AUROC was used to choose the detector, so its validation score is a little optimistic.
- Main tests, Holm corrected together: `masked` minus `prompted`; detector minus minimum probability on unseen schemas; detector
  minus the detector without blocked-probability features on unseen schemas.
- The 1.5B model runs on every third test document (332), with the jobs `main` and `samples` and the ask baseline. The
  detector trained on 0.5B answers is applied to it unchanged.

Code, features and settings are frozen from here. The test set is generated next.

After scoring RQ1 on test:

- Added an exploratory split of the RQ1 table by whether the unmasked answer was valid. The main numbers did not change.

After scoring RQ3 on test:

- No settings changed. The gain from blocked probability on unseen schemas comes from the two held-out synthetic schemas. On
  SOB alone it is zero, and the report says so.
- A rebuild of the data did not match the splits I used. I had shortened the prompt by 20 tokens after building them, so the
  1400-token limit was really 1380 for the final prompt. The limit in `config.py` is now 1380, which gives back the same files.
  No answers or results changed.

The 1.5B model was run and scored as planned, with the detector unchanged.

## Generating the answers again

About 3.5 hours on 4 CPU cores, after `make data`:

```
python -m experiments.run --split test --job main
python -m experiments.run --split test --job other
python -m experiments.run --split test --job samples
python -m experiments.ask --split test
```

For the 1.5B model, add `--model 1.5b` to each, and `--every 3` to `main` and `samples`. Its tables come from
`make tables MODEL=1.5b`.
