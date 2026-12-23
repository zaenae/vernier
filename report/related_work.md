# Related work

I checked that every arXiv id below resolves to the paper named. For the engines I read the
documentation and the mask code of the released packages (xgrammar 0.2.9, llguidance 1.11.0,
outlines-core 0.2.14).

## Engines

**Outlines** (Willard and Louf, [2307.09702](https://arxiv.org/abs/2307.09702)) turns a regex into a DFA and
builds an index from each DFA state to the tokens it allows, by running every token from every state up front.
I borrow the DFA view. I walk a trie instead of a token list, and only compute a mask when a state is reached.

**XGrammar** (Dong et al., [2411.15100](https://arxiv.org/abs/2411.15100)) handles context-free grammars with a
pushdown automaton. It splits tokens into those that can be decided from the local position alone and those that
need the stack, and caches the first kind. I don't handle recursion, so there is no stack and every token is
decided by the DFA state.

**llguidance** ([source](https://github.com/guidance-ai/llguidance)) runs a lazy regex lexer and an Earley parser
over a flat token trie at each step. Its "slicer" precomputes masks for common string contents. The flat trie with
subtree sizes in depth-first order is the layout I use, and the credit for it belongs there.

**JSONSchemaBench** (Geng et al., [2501.10868](https://arxiv.org/abs/2501.10868)) collects about 10,000 real schemas
and measures coverage, speed and output quality. I use its schemas to report how many mine supports.

## Does blocking tokens hurt?

**Grammar-Aligned Decoding** (Park et al., [2405.21047](https://arxiv.org/abs/2405.21047)) shows that masking
and renormalising at each step does not sample from the model's distribution conditioned on the grammar. Its
algorithm, ASAp, fixes this by sampling repeatedly.

**The Constraint Tax** (Ray, [2605.26128](https://arxiv.org/abs/2605.26128)) reports large losses for models under 3B.
On a calendar tool call, Qwen2.5-1.5B falls from 91.5% to 48.0% under a hard schema, though both modes were
always schema-valid.

**Constrained Decoding: Harmful or Beneficial?** (Nguyen et al., [2610.35328](https://arxiv.org/abs/2610.35328))
argues that such losses mostly come from comparing different prompts and output formats, and that with both matched,
masking does not hurt.

**Scale-Dependent Semantic Gap** (Chavan, [2609.23742](https://arxiv.org/abs/2609.23742)) finds that constrained
decoding fixes structure for 0.6B to 4B models but leaves content errors. It has only 14 tasks.

**Draft-Conditioned Constrained Decoding** (Reddy et al., [2603.03305](https://arxiv.org/abs/2603.03305)) writes a free
draft first, then decodes under the constraint with the draft in context. My "reason first" arm is a small version
of this idea.

RQ1 separates these claims by changing the prompt and the mask one at a time on the same documents.

## Correcting the distribution

**SHIM** (Özgü et al., [2608.10137](https://arxiv.org/abs/2608.10137)) trains a logistic regression or a small MLP to
predict, from parser state, lexer state and candidate token, whether an unconstrained completion ends up valid. The log
of that prediction is added to the masked logits. It targets the grammar-conditioned distribution, measured by KL,
on bit-vector and SQL grammars, and trains one model per grammar. The paper says code will be released on
publication, and I found none. My corrector would aim at field accuracy and at schemas not seen in training.

## Finding wrong fields

This is not a new problem, and RQ3 is worded with that in mind.

**HYCEDIS** (Nguyen et al., [2206.02628](https://arxiv.org/abs/2206.02628)) trained a confidence model for fields read
from document images, before LLMs were used for this. I only know it through the ExtractConf paper.

**CONSTRUCT** (Goh and Mueller, [2603.18014](https://arxiv.org/abs/2603.18014)) scores each field of a structured
output without training data and without needing token probabilities. I have read the abstract, not reproduced it.

**ExtractConf** (Kumar, [2606.24420](https://arxiv.org/abs/2606.24420)) is the closest. It trains boosted trees on token
probabilities, entropy, OCR confidence, whether the value is in the source, and agreement between two differently
prompted calls, using GPT-4o on invoice images.

**Could This BE Any More Wrong?** (Srivastava et al., [2611.30119](https://arxiv.org/abs/2611.30119)) finds that the
minimum token probability in a field is a strong signal for vision-language models (AUROC 0.74 to 0.91) and that asking
the model for its confidence is close to useless (0.53 to 0.56).

So a trained per-field confidence model already exists. What I have not found is a test of whether the probability
removed by the mask helps, on small text models under constrained decoding, with schemas held out of training and a
second model. That is the claim here. Minimum and mean token probability, agreement across samples, and asking the
model are all baselines.

## Data

**The Structured Output Benchmark** (Singh et al., [2604.25359](https://arxiv.org/abs/2604.25359)), MIT licence. Built
from HotpotQA paragraphs, almost every record with its own schema. Its published splits share
340 contexts between train and test, so I rebuild the splits.

**CORD** (Park et al., 2019), CC BY 4.0. Real receipts with human labels. I use the labelled words, not the images.
