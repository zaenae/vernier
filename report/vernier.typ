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

#set document(title: "Vernier: Constrained Decoding and Field-Level Error Detection for Structured LLM Output", author: "Zain Ahmed")
#set page(paper: "a4", margin: (x: 2cm, y: 1.7cm), numbering: "1")
#set text(font: "New Computer Modern", size: 10pt)
#set par(justify: true)
#set heading(numbering: "1.1")
#show figure.caption: set text(size: 9pt)
#show table: set text(size: 9pt)
#set table(stroke: none, inset: (x: 6pt, y: 3pt))

#align(center)[
  #text(15pt, weight: "bold")[Vernier: Constrained Decoding and Field-Level \ Error Detection for Structured LLM Output]
  #v(2pt)
  Zain Ahmed
]

#let pair(a, b, group: "all") = rq1.pairs.find(r => r.a == a and r.b == b and r.at("set") == group)
#let range(r) = [#pct(r.lo) to #pct(r.hi)]
#let trees = part("unseen schemas", "boosted trees")
#let low = part("unseen schemas", "min probability")
#let m = level("masked")
#let gain = pair("masked", "prompted")
#let big(name, method) = rq3b.results.find(r => r.part == name and r.method == method)
#let bt = big("unseen schemas", "boosted trees")

#pad(x: 1cm)[
  *Summary.* A language model can be forced to write valid JSON, but the values inside can still be wrong. I built an engine that
  keeps the JSON valid and a small checker that scores how likely each value is to be wrong. On #m.docs documents with a very small model,
  forcing valid JSON did not make the answers worse: #pct(gain.diff) points more fields were right. The checker ranked wrong values better than
  the simple methods I compared it with, but the gain was small (#fix(trees.auroc, 3) against #fix(low.auroc, 3), where 0.5 is guessing). It
  kept its lead over token probability on a bigger model without being trained again.
]

= The problem

Programs often ask a language model to read some text and fill in a form: the total on an invoice, the date of an event. The form is
described by a JSON schema. If you block every token that would break the schema, the model always returns valid JSON.

But valid is not the same as right. The total can be in the correct place, with the correct type, and be the wrong number. Nothing in the
output tells you. So I asked two questions:

+ Does forcing valid JSON make the answers worse?
+ Can we tell which values are wrong, even for schemas and models the checker has never seen?

I had planned a third part, a small model to win back any accuracy lost by blocking. I set a rule in advance to drop it if nothing was lost. Nothing was
lost on the validation data, so I dropped it.

= What others have done

*Engines.* Outlines @outlines, XGrammar @xgrammar and llguidance @llguidance already keep model output inside a schema. My engine
stores the vocabulary the way llguidance does.

*Does blocking hurt?* People disagree. Blocking tokens one step at a time does change what the model would have said @gad. One paper reports large losses for
small models @tax. Another says those losses come from comparing different prompts @harmful. So I change one thing at a time.

*Finding wrong values.* This has been done before. ExtractConf trains a similar checker on invoice images @extractconf, CONSTRUCT
scores fields without training data @construct, and Srivastava et al. found that the lowest token probability is a strong sign for models that
read images @wrong. I test the idea on small text models with forced JSON, on schemas kept out of training and on a second model. I also try one new
signal: how much probability was blocked.

= How the engine works

The engine turns a schema into a state machine. Each state knows which characters can come next. While the model writes, Rust code looks up
which tokens fit the current state and blocks the rest. It remembers the answer, so coming back to the same state is almost free. If the model is about
to run out of room, the engine writes the shortest valid ending.

Inside a string, nearly every token is allowed, which made those lookups slow. Allowing plain text tokens in groups fixed that. The slowest 1% of
lookups went from 1,487 µs to 38 µs on 50 schemas.

#let ok = coverage.filter(r => r.why == none).len()
The engine handles #ok of the #coverage.len() schemas in JSONSchemaBench (#pct(ok / coverage.len())%) @bench. For the others it says why
not. The most common reason is `pattern`. It does not support schemas that refer to themselves, and it always writes the keys in the order of the schema.

#let engine(name, key) = fix(mid(speed.at(name).at(key)), 2)
#figure(
  table(columns: 5, align: (left, right, right, right, right),
    table.hline(),
    [], [typical setup (ms)], [slowest 1% of setups (ms)], [typical lookup (µs)], [average per token (µs)],
    table.hline(stroke: 0.5pt),
    ..(("vernier", "Vernier"), ("xgrammar", "XGrammar"), ("llguidance", "llguidance")).map(((n, label)) => (
      label, engine(n, "compile p50 ms"), engine(n, "compile p99 ms"), engine(n, "mask p50 us"),
      engine(n, "compile + all masks, mean per token us"))).flatten(),
    table.hline()),
  caption: [Speed on #speed.schemas schemas that all three engines accept, one document each. The last column includes setup. Typical means the median. 4 cores of an Intel
    Xeon, XGrammar 0.2.9, llguidance 1.11.0.],
) <speed>

Vernier is faster than XGrammar in this test mainly because its setup is quicker (@speed). If one schema is used many times, the gap gets smaller. llguidance
is faster than both. XGrammar and llguidance also support schemas that refer to themselves.

= How I tested it

*Models.* Qwen2.5-0.5B-Instruct for most tests and Qwen2.5-1.5B-Instruct as the second model @qwen, both on a CPU.

*Documents.* Three kinds: short Wikipedia texts from SOB, where almost every text has its own schema @sob, receipts from CORD @cord, and short business
messages that I generated from eight schemas. Two of those eight appear only in the test set. SOB's own splits share some texts, so I split it again with no text or schema in two splits.

#figure(
  table(columns: 4, align: (left, right, right, right),
    table.hline(),
    [], [training], [validation], [test],
    table.hline(stroke: 0.5pt),
    [SOB], [1,200], [200], [600],
    [CORD], [500], [96], [96],
    [generated], [400], [100], [300],
    table.hline()),
  caption: [Number of documents.],
)

*What counts as right.* Each value is compared with the correct answer. Capital letters, extra spaces and punctuation at the ends are ignored. Values longer than 60
characters are not scored.

*The checker.* It is a set of boosted decision trees that looks at 25 signals for each value. Some examples are how sure the model was, how close its
second choice was, how long the value is, and whether the value appears in the text. I compare it with five simple methods: the average and the lowest token probability,
asking the model five times and counting how often it agrees, asking the model if the value is right, and the value's position in a list.

*Keeping it fair.* I finished the checker before generating any test answers and scored it on them once. I named three main tests in advance and corrected them for being
three @holm. Everything else is extra and should be read with more care. The ranges in this report are 95% intervals from resampling the documents 10,000 times.

*One change along the way.* On the validation data, three answers got stuck repeating themselves and made up a quarter of the values for new schemas. They were all wrong and easy
to spot, which made the checker look better than it was (0.89 instead of 0.82). So before generating the test answers, I decided to count only values from finished answers that
also exist in the correct answer.

= Results

== Forcing valid JSON does not hurt

#figure(image("figures/accuracy-0.5b-" + split + ".svg", width: 80%),
  caption: [Correct fields for the 0.5B model on #m.docs test documents (#m.fields fields).]) <accuracy>

With the same prompt, correct fields went from #pct(level("prompted").accuracy)% to #pct(m.accuracy)% when I turned blocking on. That is #pct(gain.diff) points (range #range(gain), corrected
p = #fix(tests.at(0).at("p holm"), 3)). Without blocking, only #pct(level("prompted").valid)% of the answers were valid JSON.

#let good = pair("masked", "prompted", group: "prompted was valid")
#let bad = pair("masked", "prompted", group: "prompted was not valid")
The gain seems to come from repairing the broken answers. On the #level("masked", group: "prompted was not valid").docs documents where the answer was not valid without blocking,
it added #pct(bad.diff) points (#range(bad)). On the other #level("masked", group: "prompted was valid").docs it made no clear difference (#pct(good.diff), #range(good)). I
only looked at this split after seeing the main result.

#let bare = pair("masked_bare", "masked")
#let reason = pair("reason", "masked")
The prompt mattered more than the blocking (@accuracy). Leaving the schema out of the prompt cost #fix(calc.abs(100 * bare.diff), 1) points, and letting the model reason first cost
#fix(calc.abs(100 * reason.diff), 1). This fits the paper that blames the prompts @harmful. I did not see the large losses in @tax, but that paper used different tasks and prompts.

== The checker finds some of the wrong values

I measure this with AUROC. Take one wrong value and one right value at random. AUROC is how often the method finds the wrong one more doubtful. Guessing gives 0.5 and a perfect
method gives 1.

#figure(image("figures/detection-0.5b-" + split + ".svg", width: 100%),
  caption: [How well each method tells wrong values from right ones, with 95% ranges. Logistic regression is a simpler version of the checker.]) <detection>

On schemas it had never seen, the checker scored #fix(trees.auroc, 3). The best simple method, the lowest token probability, scored #fix(low.auroc, 3) (@detection). The gain of
#fix(trees.diff, 3) is real (range #fix(trees.at("diff lo"), 3) to #fix(trees.at("diff hi"), 3), corrected p < 0.001) but small. In practice, if you check the 10% most
doubtful values, you find #pct(trees.at("caught at 10%"))% of the mistakes instead of #pct(low.at("caught at 10%"))%. Asking the model if it was right was no better than guessing
(#fix(part("unseen schemas", "ask the model").auroc, 2)).

On schemas it had seen in training, the checker did much better: #fix(part("seen schemas", "boosted trees").auroc, 3) against #fix(part("seen schemas", "min probability").auroc, 3).
Some of that is because the documents are different. On the generated messages alone, it scored #fix(part("synth seen", "boosted trees").auroc, 3) on known schemas and
#fix(part("synth held out", "boosted trees").auroc, 3) on new ones, though the new ones may also just be harder. If you can, train it on the schema you plan to use.

The checker is not only finding hard documents. Inside the #checks.at("sob documents with right and wrong fields") SOB documents that had both right and wrong values, it scored
#fix(checks.at("mean AUROC inside a document").at("boosted trees"), 3) on average, against #fix(checks.at("mean AUROC inside a document").at("min probability"), 3) for the lowest token
probability.

#figure(image("figures/reliability-0.5b-" + split + ".svg", width: 42%),
  caption: [Predicted chance of being wrong against how often values were really wrong, in ten equal groups, all schemas.]) <reliability>

The chances it gives are about right (@reliability). On new schemas they are off by #fix(trees.ece, 3) on average, a little worse than the #fix(low.ece, 3) of the lowest token
probability.

== Which signals matter

#let names = ("probability": "token probability", "entropy": "spread over choices", "gap": "gap to second choice", "blocked": "blocked probability", "field": "type of field",
  "length": "length", "source": "found in the text")
#let drop(name, g) = { let r = part(name, "without " + g); [#fix(r.diff, 3)] }
#figure(
  table(columns: 5, align: (left, right, right, right, right),
    table.hline(),
    [signals removed], [new schemas], [new, SOB only], [new, generated only], [known schemas],
    table.hline(stroke: 0.5pt),
    ..names.pairs().map(((g, label)) => (label, drop("unseen schemas", g), drop("unseen schemas, public only", g), drop("synth held out", g),
      drop("seen schemas", g))).flatten(),
    table.hline()),
  caption: [Change in AUROC when I remove one group of signals and train again. A minus means the checker got worse.],
) <ablation>

#let b = tests.at(2)
I expected the blocked probability to be a good sign: if the model wanted to write something it was not allowed to, maybe the value is wrong. It did add
#fix(b.diff, 3) on new schemas (range #fix(b.lo, 3) to #fix(b.hi, 3), corrected p < 0.001). But all of that comes from the two schemas I wrote myself. On the public SOB
schemas it adds nothing (@ablation). It did help on receipts, which the checker had seen in training: without it the score there changes by #fix(part("cord", "without blocked").diff, 3).
So I would not say it helps in general. No group matters much alone, because the signals overlap.

== What kind of mistakes there are

#figure(
  table(columns: 4, align: (left, right, right, right),
    table.hline(),
    [mistake], [fields], [share], [flagged],
    table.hline(stroke: 0.5pt),
    ..errors.types.map(t => (t.type, str(t.count), pct(t.share) + "%",
      if t.flagged == none { "–" } else { str(calc.round(100 * t.flagged)) + "%" })).flatten(),
    table.hline()),
  caption: [All #errors.wrong wrong fields with blocking on, sorted by the rules in `experiments/errors.py`. Flagged means the checker's raw score was above 0.5. A value that was left
    out has no score.],
) <errors>

About half of the mistakes are values taken from the wrong place (@errors). They are in the text, or belong to another field. The checker misses many of these because
the model was sure of them. It is better at catching values that are not in the text at all. It almost never catches a wrong true/false.

Some mistakes are only the strict scoring, like "Western" instead of "Westerns". And if the model skips one item in a list, every item after it counts as wrong:
#checks.at("right value at another position") of the #checks.at("wrong list fields") wrong list values were right but in another position.

== A bigger model

#let big-pair = rq1b.pairs.find(r => r.a == "masked" and r.b == "prompted" and r.at("set") == "all")
#let big-arm(arm) = rq1b.levels.find(r => r.arm == arm and r.at("set") == "all")
I ran the 1.5B model on every third test document (#big-arm("masked").docs). Blocking took correct fields from #pct(big-arm("prompted").accuracy)% to
#pct(big-arm("masked").accuracy)%. The difference of #pct(big-pair.diff) points could be chance (range #range(big-pair)), but a loss of 2 points, which is what I was looking for, is
unlikely.

#figure(
  table(columns: 5, align: (left, right, right, right, right),
    table.hline(),
    [schemas], [fields], [lowest token probability], [checker], [difference],
    table.hline(stroke: 0.5pt),
    ..("unseen schemas", "unseen schemas, public only", "synth held out", "seen schemas", "cord").map(n => {
      let d = big(n, "boosted trees")
      ((("unseen schemas": "new", "unseen schemas, public only": "new, SOB only", "synth held out": "new, generated only", "seen schemas": "known",
        "cord": "known, receipts only").at(n)), str(d.fields), fix(big(n, "min probability").auroc, 3), fix(d.auroc, 3),
       [#fix(d.diff, 3) (#fix(d.at("diff lo"), 3) to #fix(d.at("diff hi"), 3))])
    }).flatten(),
    table.hline()),
  caption: [AUROC on answers from the 1.5B model. The checker was trained only on answers from the 0.5B model.],
) <second>

The checker still worked without being trained again (@second). On new schemas it scored #fix(bt.auroc, 3), which is #fix(bt.diff, 3) better than the lowest token probability. What it had
learned about receipts did not carry over as well. There it dropped from #fix(part("cord", "boosted trees").auroc, 3) to #fix(big("cord", "boosted trees").auroc, 3), and asking the
model five times did better (#fix(big("cord", "agreement").auroc, 3)). Blocked probability did not help here either. On known schemas the checker was better without it, by
#fix(big("seen schemas", "without blocked").diff, 3).

= Limits

- I tested two small models from the same family. Larger models may behave differently.
- The texts are short, and from SOB I could only use schemas my engine supports, about one in five records.
- The scoring is strict, so some answers a person would accept count as wrong. The checker learns that strictness too.
- List items are compared by position, which is harsh when the order does not matter.
- The main score leaves out values that do not exist in the correct answer. With those included, the checker scores
  #fix(part("unseen schemas, every field", "boosted trees").auroc, 3) on new schemas, against #fix(part("unseen schemas, every field", "min probability").auroc, 3) for the lowest token probability.
- The checker cannot warn about a value the model left out.
- I wrote the generated messages and their schemas myself, so those results say little about real documents.

#bibliography("refs.yml", style: "ieee", title: "References")
