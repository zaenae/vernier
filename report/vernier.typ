#let split = sys.inputs.at("split", default: "test")
#let read-json(name) = json("../results/" + name + ".json")
#let rq1 = read-json("rq1-0.5b-" + split)
#let rq3 = read-json("rq3-0.5b-" + split)
#let speed = read-json("speed")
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

// ABSTRACT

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
allowed in one go, which cut the 99th percentile mask time from 1,487 µs to 38 µs.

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
advance and are Holm corrected @holm. The rest is exploratory. The test set was used once.

*A change of metric.* On validation, three answers that got stuck repeating list items supplied a quarter of the unseen-schema fields.
All were wrong and easy to spot, and they lifted the detector from 0.82 to 0.89 AUROC. Before generating any test answers, I limited the main metric to
fields of finished answers that exist in the gold document.

// RESULTS

#bibliography("refs.yml", style: "ieee", title: "References")
