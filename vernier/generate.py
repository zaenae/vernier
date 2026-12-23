import numpy as np
import torch

STATS = ("raw", "logp", "entropy", "gap", "blocked", "top_blocked")


class Row:
    """One answer being written. dfa is None for free text."""

    def __init__(self, src, dfa=None, reason=0, bridge=(), temperature=0.0):
        self.src, self.dfa, self.temperature = src, dfa, temperature
        self.reason = reason  # free tokens still allowed before the mask starts
        self.bridge = list(bridge)  # fixed tokens between the reasoning and the answer
        self.forced = []
        self.state = 0
        self.toks, self.stats = [], []
        self.start = 0  # where the answer begins in toks
        self.end = None

    def free(self):
        return self.dfa is None or self.reason > 0


@torch.inference_mode()
def generate(model, eos, prompts, rows, max_new=512, seed=0):
    """Fill in rows, each continuing prompts[row.src]. Rows with the same prompt share its cache."""
    n = max(map(len, prompts))
    ids = torch.tensor([[eos[0]] * (n - len(p)) + p for p in prompts])
    mask = torch.tensor([[0] * (n - len(p)) + [1] * len(p) for p in prompts])
    pos = (mask.cumsum(1) - 1).clamp(min=0)
    out = model.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True)
    src = torch.tensor([r.src for r in rows])
    cache, hidden = out.past_key_values, out.last_hidden_state[:, -1][src]
    cache.batch_select_indices(src)
    mask, pos = mask[src], pos[src, -1:]
    head = model.lm_head.weight.float()
    rng = torch.Generator().manual_seed(seed)
    live = list(rows)
    masks = {}
    for step in range(max_new):
        # bfloat16 logits tie often, so the last layer runs in float32
        logits = hidden.float() @ head.T
        chosen, stats = choose(live, logits, masks, eos, rng)
        keep = []
        for i, (r, t, stat) in enumerate(zip(live, chosen, stats)):
            if advance(r, t, stat, eos):
                keep.append(i)
        if not keep or step == max_new - 1:
            break
        if len(keep) < len(live):
            idx = torch.tensor(keep)
            live = [live[i] for i in keep]
            cache.batch_select_indices(idx)
            mask, pos = mask[idx], pos[idx]
        mask = torch.cat([mask, mask.new_ones(len(live), 1)], 1)
        pos = pos + 1
        last = torch.tensor([[r.toks[-1]] for r in live])
        out = model.model(input_ids=last, attention_mask=mask, position_ids=pos, past_key_values=cache,
                          use_cache=True)
        hidden = out.last_hidden_state[:, -1]
    for r in rows:
        r.end = r.end or "length"
    return rows


def advance(r, t, stat, eos):
    """Record token t. False once the row is finished."""
    if r.free() and not r.forced and t not in eos:
        r.toks.append(t)
        r.stats.append(stat)
        r.reason -= 1
        if r.dfa is not None and r.reason == 0:
            r.forced = list(r.bridge)
        return True
    if r.dfa is None:
        r.end = "eos"
        return False
    if r.reason > 0:  # stopped reasoning early
        r.reason = 0
        r.forced = list(r.bridge)
    if r.forced:
        r.toks.append(r.forced.pop(0))
        r.stats.append(None)
        r.start = len(r.toks)
        return True
    if t == eos[0]:
        r.end = "eos"
        return False
    r.toks.append(t)
    r.stats.append(stat)
    r.state = r.dfa.step(r.state, t)
    return True


def choose(rows, logits, masks, eos, rng):
    logp = logits.log_softmax(-1)
    allowed = torch.ones_like(logp, dtype=torch.bool)
    for i, r in enumerate(rows):
        if not r.free():
            key = id(r.dfa), r.state
            if key not in masks:
                bits = np.unpackbits(np.frombuffer(r.dfa.mask(r.state), np.uint8), bitorder="little")
                masks[key] = torch.from_numpy(bits[:logp.shape[1]].astype(bool))
            allowed[i] = masks[key]
    raw_top = logp.argmax(-1)
    cut = logp.masked_fill(~allowed, -torch.inf)
    mass = cut.logsumexp(-1, keepdim=True)
    cut = cut - mass
    p = cut.exp()
    entropy = -(p * cut.clamp(min=-100)).sum(-1)
    top2 = p.topk(2).values
    picks = cut.argmax(-1)
    for i, r in enumerate(rows):
        if r.temperature and not r.free():
            picks[i] = torch.multinomial((cut[i] / r.temperature).softmax(-1), 1, generator=rng)
    at = torch.arange(len(rows))
    cols = [logp[at, picks], cut[at, picks], entropy, top2[:, 0] - top2[:, 1], 1 - mass[:, 0].exp(),
            (~allowed[at, raw_top]).float()]
    stats = [[round(x, 4) for x in line] for line in torch.stack(cols, 1).tolist()]
    return picks.tolist(), stats
