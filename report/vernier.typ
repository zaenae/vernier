#let split = sys.inputs.at("split", default: "test")
#let read-json(name) = json("../results/" + name + ".json")
#let rq1 = read-json("rq1-0.5b-" + split)
#let rq3 = read-json("rq3-0.5b-" + split)
#let rq1b = read-json("rq1-1.5b-" + split)
#let rq3b = read-json("rq3-1.5b-" + split)
#let tests = read-json("main-tests-0.5b-" + split)
#let errors = read-json("errors-0.5b-" + split)
#let checks = read-json("checks-0.5b-" + split)
#let speed = read-json("speed_large")
#let coverage = read-json("coverage_0") + read-json("coverage_1")

#let fix(x, d) = {
  let s = str(calc.round(calc.abs(x), digits: d))
  if d > 0 and not s.contains(".") { s += "." }
  if d > 0 { s += "0" * (d - s.split(".").at(1).len()) }
  if x < 0 and float(s) != 0 { "−" + s } else { s }
}
#let pct(x) = fix(100 * x, 1)
#let mid(xs) = xs.sorted().at(calc.floor(xs.len() / 2))
#let level(arm, group: "all") = rq1.levels.find(r => r.arm == arm and r.at("set") == group)
#let part(name, method) = rq3.results.find(r => r.part == name and r.method == method)

#set page(paper: "a4", margin: 2cm, numbering: "1")
#set text(font: "New Computer Modern", size: 10pt)
#set par(justify: true)
#set heading(numbering: "1.1")
#show figure.caption: set text(size: 9pt)
#show table: set text(size: 9pt)
#set table(stroke: none, inset: (x: 6pt, y: 3pt))

#align(center)[
  #text(16pt, weight: "bold")[Vernier: finding wrong fields in valid JSON]
  #v(2pt)
  zaenae
]

#let unseen = rq3.results.filter(r => r.part == "unseen schemas")
#let headline = unseen.find(r => r.method == "boosted trees")
#let simple = unseen.find(r => r.method == "min probability")
#let mask-gain = rq1.pairs.find(r => r.a == "masked" and r.b == "prompted" and r.at("set") == "all")
#pad(x: 1cm)[
  *Abstract.* Constrained decoding makes a language model write JSON that fits a schema, but not JSON that is right. On
  #level("masked").docs documents and a 0.5B model, blocking tokens does not cost accuracy: with the same prompt, #pct(mask-gain.diff) points more fields are right
  (95% interval #pct(mask-gain.lo) to #pct(mask-gain.hi)). I then train a small detector that gives each field a chance of being wrong. On schemas it has not
  seen, it reaches an AUROC of #fix(headline.auroc, 3), against #fix(simple.auroc, 3) for the lowest token probability, and it keeps its lead on a 1.5B model it was
  not trained on. The gain is small. A new feature, the probability removed by the mask, does not help on unseen public schemas.
]

= Problem

A language model that is only allowed to write tokens that fit a JSON schema always returns valid JSON. The values can
still be wrong, and nothing in the output says which ones. I ask two questions about small models on plain text.

+ How much field accuracy does blocking tokens cost?
+ Can wrong fields be found better than with token probability alone, on schemas and on a model the detector has not seen?

A third question, whether a small model can win back the accuracy lost to blocking, was dropped by a rule fixed in advance:
on validation, blocking lost nothing.

= Related work

*Engines.* Outlines turns a regular expression into a state machine and indexes the tokens each state allows @outlines.
XGrammar uses a pushdown automaton and caches the tokens that can be decided without the stack @xgrammar. llguidance walks
a flat token trie with a lexer and an Earley parser @llguidance. My engine uses its trie layout.

*Does blocking hurt?* Masking and renormalising at each step does not sample from the model's distribution conditioned on
the grammar @gad. Ray reports large losses for models under 3B @tax. Nguyen et al. argue that such losses come from
comparing different prompts and formats @harmful. My first experiment changes the prompt and the mask one at a time.

*Finding wrong fields.* This is not a new task. ExtractConf trains boosted trees on token probabilities, whether the value is
in the source and agreement between two calls, on invoice images @extractconf. CONSTRUCT scores fields without training
data @construct. Srivastava et al. find the lowest token probability a strong signal for vision-language models, and asking the
model close to useless @wrong. What I add is a test on small text models under constrained decoding, with schemas
held out, a second model, and one new group of features: how much probability the mask removed.

= The engine

A schema is compiled in two steps. Python turns it into a nondeterministic automaton over bytes. Rust makes that
deterministic by subset construction. At decoding time, Rust walks a trie of the vocabulary from the current state and
returns the allowed tokens, and keeps the mask for the next visit to the same state. When the token budget is nearly used up,
the shortest ending that completes the document is written instead.

Most states inside a string allow nearly every token. Tokens that are plain text are therefore grouped by length and
allowed in one go, which cut the 99th percentile mask time from 1,487 µs to 38 µs on 50 schemas.

#let ok = coverage.filter(r => r.why == none).len()
The engine supports #ok of #coverage.len() schemas (#pct(ok / coverage.len())%) in JSONSchemaBench @bench. It refuses the rest
with a reason. The most common one is `pattern`. Recursion is not supported. Objects are written with their declared keys, in order.

#let engine(name, key) = fix(mid(speed.at(name).at(key)), 2)
#figure(
  table(columns: 5, align: (left, right, right, right, right),
    table.hline(),
    [], [compile p50 (ms)], [compile p99 (ms)], [mask p50 (µs)], [mean per token (µs)],
    table.hline(stroke: 0.5pt),
    ..("vernier", "xgrammar", "llguidance").map(n => (
      n, engine(n, "compile p50 ms"), engine(n, "compile p99 ms"), engine(n, "mask p50 us"),
      engine(n, "compile + all masks, mean per token us"))).flatten(),
    table.hline()),
  caption: [Median of three runs on #speed.schemas schemas that all three engines accept. The last column includes compiling. 4 cores of an Intel
    Xeon. xgrammar 0.2.9, llguidance 1.11.0.],
) <speed>

Vernier is faster than XGrammar overall on these schemas because it compiles faster, and slower than llguidance (@speed). Both
also handle recursive grammars, which mine does not.

= Setup

*Models.* Qwen2.5-0.5B-Instruct, with Qwen2.5-1.5B-Instruct as the second model @qwen. Both run in bfloat16 on a CPU.

*Data.* The Structured Output Benchmark (SOB) has Wikipedia paragraphs, almost every record with its own schema @sob. CORD has
receipts @cord. I also generate short business messages with eight schemas, two of them only in the test set. SOB's
published splits share texts, so I group records that share a text or schema and split again. The sizes for training,
validation and test are 1,200/200/600 (SOB), 500/96/96 (CORD) and 400/100/300 (synthetic).

*Scoring.* A field is a leaf of the gold JSON. Text is compared after normalising case, spaces and outer punctuation, numbers as
numbers. Gold text over 60 characters is not scored.

*Arms.* The main comparison is the same prompt with and without the mask. Four more arms change the output format, the
layout, whether the schema is in the prompt, and whether the model may reason first.

*Detector.* One row per field with 25 features in seven groups: token probability, entropy, gap between the first two choices,
blocked probability, field type, length, and whether the value is in the source text. Logistic regression and boosted trees were tuned
on validation, and boosted trees won. Baselines are the mean and the lowest token probability, agreement over five samples,
asking the model if the field is right, and the item number in a list.

*Statistics.* 95% intervals come from 10,000 paired bootstrap resamples over documents. Three main tests were named in
advance and are Holm corrected @holm. The rest is exploratory. The detector was fixed before the test
set was generated, and scored on it once. The checks added later are exploratory.

*A change of metric.* On validation, three answers that got stuck repeating list items supplied a quarter of the unseen-schema fields.
All were wrong and easy to spot, and they lifted the detector from 0.82 to 0.89 AUROC. Before generating any test answers, I limited the main metric to
fields of finished answers that exist in the gold document.

= Results

== Blocking tokens does not hurt

#let pair(a, b, group: "all") = rq1.pairs.find(r => r.a == a and r.b == b and r.at("set") == group)
#let points(r) = [#pct(r.diff) points (95% interval #pct(r.lo) to #pct(r.hi))]
#let m = level("masked")
#figure(image("figures/accuracy-0.5b-" + split + ".svg", width: 80%),
  caption: [Field accuracy of the 0.5B model on #m.docs test documents, #m.fields fields.]) <accuracy>

With the same prompt, blocking raises field accuracy by #points(pair("masked", "prompted")), Holm corrected p = #fix(tests.at(0).at("p holm"), 3).
Only #pct(level("prompted").valid)% of the answers without the mask are valid.

The gain seems to come from those invalid answers. On the #level("masked", group: "prompted was valid").docs documents where the unmasked answer was valid, the difference is
#points(pair("masked", "prompted", group: "prompted was valid")). On the other #level("masked", group: "prompted was not valid").docs it is
#points(pair("masked", "prompted", group: "prompted was not valid")). I added this split after seeing the main number, so it is exploratory.

What the model is asked matters more than what it is allowed to write (@accuracy). Leaving the schema out of the prompt changes accuracy by
#points(pair("masked_bare", "masked")), and reasoning first by #points(pair("reason", "masked")). This agrees with Nguyen et al. @harmful. I do
not see the large loss of The Constraint Tax @tax, but its tasks and prompts are different.

== Some wrong fields can be found

#figure(image("figures/detection-0.5b-" + split + ".svg", width: 100%),
  caption: [How well each method ranks wrong fields above right ones, with 95% intervals.]) <detection>

#let trees = part("unseen schemas", "boosted trees")
#let low = part("unseen schemas", "min probability")
On unseen schemas the detector reaches an AUROC of #fix(trees.auroc, 3), against #fix(low.auroc, 3) for the best baseline, the lowest token
probability (@detection). The difference is #fix(trees.diff, 3) (#fix(trees.at("diff lo"), 3) to #fix(trees.at("diff hi"), 3), Holm corrected p < 0.001). It is a
real gain and a small one. Checking the 10% most doubtful fields finds #pct(trees.at("caught at 10%"))% of the errors, against
#pct(low.at("caught at 10%"))%. Asking the model is no better than guessing (#fix(part("unseen schemas", "ask the model").auroc, 2)).

On schemas seen in training the detector is much better: #fix(part("seen schemas", "boosted trees").auroc, 3) against #fix(part("seen schemas", "min probability").auroc, 3).
Part of that gap is the data and not the schema, because most unseen schemas are from SOB. Within the synthetic set, where the kind of text is the same,
it scores #fix(part("synth seen", "boosted trees").auroc, 3) on seen schemas and #fix(part("synth held out", "boosted trees").auroc, 3) on held-out ones. The held-out schemas may also be harder, but this
suggests training the detector on the schema you will use, if you can.

The detector does not only pick out hard documents. Inside SOB documents that have both right and wrong fields
(#checks.at("sob documents with right and wrong fields") of them), its mean AUROC is #fix(checks.at("mean AUROC inside a document").at("boosted trees"), 3), against
#fix(checks.at("mean AUROC inside a document").at("min probability"), 3) for the lowest token probability.

#figure(image("figures/reliability-0.5b-" + split + ".svg", width: 42%),
  caption: [Predicted against real share of wrong fields, all schemas, ten equal groups. Both methods are scaled on validation.]) <reliability>

The predicted chances are roughly right (@reliability), but on unseen schemas the calibration error of the detector is #fix(trees.ece, 3), slightly worse than
#fix(low.ece, 3) for the lowest token probability.

== Which features matter

#let groups = ("probability", "entropy", "gap", "blocked", "field", "length", "source")
#let drop(name, g) = { let r = part(name, "without " + g); [#fix(r.diff, 3)] }
#figure(
  table(columns: 5, align: (left, right, right, right, right),
    table.hline(),
    [group removed], [unseen], [unseen, SOB only], [held-out synthetic], [seen],
    table.hline(stroke: 0.5pt),
    ..groups.map(g => (g, drop("unseen schemas", g), drop("unseen schemas, public only", g), drop("synth held out", g),
      drop("seen schemas", g))).flatten(),
    table.hline()),
  caption: [Change in AUROC when one group of features is removed and the detector is trained again.],
) <ablation>

#let b = tests.at(2)
#let bs = part("unseen schemas, public only", "without blocked")
Blocked probability was the group I made a claim about. It adds #fix(b.diff, 3) AUROC on unseen schemas (#fix(b.lo, 3) to #fix(b.hi, 3), Holm corrected p < 0.001). That
number hides a split: all of it comes from the two synthetic schemas I wrote, and on SOB it adds nothing (@ablation). It
helps on CORD, whose schema was seen in training, where removing it changes AUROC by #fix(part("cord", "without blocked").diff, 3). So I would
not claim that blocked probability helps in general. No single group carries the detector, since they overlap.

== What goes wrong

#figure(
  table(columns: 4, align: (left, right, right, right),
    table.hline(),
    [type], [fields], [share], [flagged],
    table.hline(stroke: 0.5pt),
    ..errors.types.map(t => (t.type, str(t.count), pct(t.share) + "%",
      if t.flagged == none { "–" } else { str(calc.round(100 * t.flagged)) + "%" })).flatten(),
    table.hline()),
  caption: [All #errors.wrong wrong fields of the masked arm, sorted by rules in `experiments/errors.py`. Flagged means the detector's raw score is above 0.5. A field that
    was left out has no score.],
) <errors>

About half of the errors are copied from the wrong place (@errors): the value is in the text, or belongs to another field. The detector
flags only some of those, because the model is often sure of them. Values that are not in the text are caught more often. Wrong true/false answers and wrong nulls are
almost never flagged. Some errors are only errors under exact matching, such as "Western" for "Westerns". One item left out of a list also shifts
every item after it: #checks.at("right value at another position") of the #checks.at("wrong list fields") wrong list fields have the right value at another position.

== A second model

#let big(name, method) = rq3b.results.find(r => r.part == name and r.method == method)
#let big-pair = rq1b.pairs.find(r => r.a == "masked" and r.b == "prompted" and r.at("set") == "all")
#let big-arm(arm) = rq1b.levels.find(r => r.arm == arm and r.at("set") == "all")
#let bt = big("unseen schemas", "boosted trees")
I ran the 1.5B model on every third test document (#big-arm("masked").docs). Blocking changes its field accuracy from #pct(big-arm("prompted").accuracy)% to
#pct(big-arm("masked").accuracy)%, a difference of #pct(big-pair.diff) points (#pct(big-pair.lo) to #pct(big-pair.hi)). The interval includes zero and rules out the 2-point loss I looked for.

#figure(
  table(columns: 5, align: (left, right, right, right, right),
    table.hline(),
    [schemas], [fields], [lowest token probability], [detector], [difference],
    table.hline(stroke: 0.5pt),
    ..("unseen schemas", "unseen schemas, public only", "synth held out", "seen schemas", "cord").map(n => {
      let d = big(n, "boosted trees")
      ((("unseen schemas": "unseen", "unseen schemas, public only": "unseen, SOB only", "synth held out": "unseen, synthetic only", "seen schemas": "seen",
        "cord": "seen, CORD only").at(n)), str(d.fields), fix(big(n, "min probability").auroc, 3), fix(d.auroc, 3),
       [#fix(d.diff, 3) (#fix(d.at("diff lo"), 3) to #fix(d.at("diff hi"), 3))])
    }).flatten(),
    table.hline()),
  caption: [AUROC on answers of the 1.5B model. The detector was trained only on answers of the 0.5B model.],
) <second>

The detector works on this model without being trained again (@second). On unseen schemas its lead is #fix(bt.diff, 3). What it learned about one schema carries over less well: on
CORD it falls from #fix(part("cord", "boosted trees").auroc, 3) to #fix(big("cord", "boosted trees").auroc, 3), and agreement over five samples does better there
(#fix(big("cord", "agreement").auroc, 3)). Blocked probability does not help here either. On seen schemas the detector is better without it, by #fix(big("seen schemas", "without blocked").diff, 3).


= Limits

- Two small models of one family, on a CPU. Nothing here says what happens with larger models.
- The texts are short, at most 1,380 prompt tokens, and SOB keeps only schemas my engine supports. That leaves about one record in five.
- Exact match counts some correct answers as wrong. The detector learns those rules along with real errors.
- List items are matched by position, which is harsh on lists with no natural order.
- The main metric leaves out fields that do not exist in the gold document. With every field included the detector scores
  #fix(part("unseen schemas, every field", "boosted trees").auroc, 3) on unseen schemas, against #fix(part("unseen schemas, every field", "min probability").auroc, 3) for the lowest token probability.
- The detector cannot flag a value that the model left out.
- The synthetic texts and schemas are my own, so results on them say little about real documents.

#bibliography("refs.yml", style: "ieee", title: "References")
