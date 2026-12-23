use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

const DEAD: u32 = u32::MAX;

// flat trie in depth-first order, the layout llguidance uses
struct Trie {
    byte: Vec<u8>,
    depth: Vec<u8>,
    skip: Vec<u32>,
    first: Vec<u32>,
    ids: Vec<u32>,
}

impl Trie {
    fn new(mut toks: Vec<(&[u8], u32)>) -> Trie {
        toks.sort();
        let mut t = Trie { byte: vec![], depth: vec![], skip: vec![], first: vec![], ids: vec![] };
        let mut open: Vec<usize> = vec![];
        let mut prev: &[u8] = &[];
        for (tok, id) in toks {
            let common = tok.iter().zip(prev).take_while(|(a, b)| a == b).count();
            for node in open.drain(common..) {
                t.skip[node] = t.byte.len() as u32;
            }
            for (d, &b) in tok.iter().enumerate().skip(common) {
                open.push(t.byte.len());
                t.byte.push(b);
                t.depth.push(d as u8);
                t.skip.push(0);
                t.first.push(t.ids.len() as u32);
            }
            t.ids.push(id);
            prev = tok;
        }
        for node in open {
            t.skip[node] = t.byte.len() as u32;
        }
        t.first.push(t.ids.len() as u32);
        t
    }
}

struct Tables {
    toks: Vec<Vec<u8>>,
    trie: Trie,
    // plain tokens are whole characters that need no escape. plain[n] is the mask of those with
    // at most n characters, rest is a trie of all other tokens
    plain: Vec<Vec<u8>>,
    rest: Trie,
    eos: u32,
}

fn is_plain(tok: &[u8]) -> bool {
    std::str::from_utf8(tok).is_ok() && tok.iter().all(|&b| b >= 0x20 && b != b'"' && b != b'\\')
}

#[pyclass(frozen)]
struct Vocab(Arc<Tables>);

#[pymethods]
impl Vocab {
    // tokens that must never be produced are passed as empty bytes
    #[new]
    fn new(toks: Vec<Vec<u8>>, eos: u32) -> PyResult<Vocab> {
        if toks.iter().any(|t| t.len() > 255) {
            return Err(PyValueError::new_err("token longer than 255 bytes"));
        }
        let all: Vec<_> =
            toks.iter().enumerate().filter(|(_, t)| !t.is_empty()).map(|(i, t)| (t.as_slice(), i as u32)).collect();
        let (easy, hard): (Vec<_>, Vec<_>) = all.iter().partition(|(t, _)| is_plain(t));
        let chars = |t: &[u8]| String::from_utf8_lossy(t).chars().count();
        let most = easy.iter().map(|(t, _)| chars(t)).max().unwrap_or(0);
        let mut plain = vec![vec![0u8; toks.len().div_ceil(8)]; most + 1];
        for (t, id) in easy {
            for mask in &mut plain[chars(t)..] {
                mask[id as usize / 8] |= 1 << (id % 8);
            }
        }
        let (trie, rest) = (Trie::new(all), Trie::new(hard));
        Ok(Vocab(Arc::new(Tables { toks, trie, plain, rest, eos })))
    }

    fn __len__(&self) -> usize {
        self.0.toks.len()
    }
}

#[pyclass]
struct Dfa {
    vocab: Arc<Tables>,
    class: [u8; 256],
    width: usize,
    next: Vec<u32>,
    accept: Vec<bool>,
    masks: HashMap<u32, Py<PyBytes>>,
}

fn closure(set: &mut Vec<u32>, eps: &[Vec<u32>], seen: &mut [bool]) {
    let mut i = 0;
    for &s in set.iter() {
        seen[s as usize] = true;
    }
    while i < set.len() {
        for &t in &eps[set[i] as usize] {
            if !seen[t as usize] {
                seen[t as usize] = true;
                set.push(t);
            }
        }
        i += 1;
    }
    for &s in set.iter() {
        seen[s as usize] = false;
    }
    set.sort_unstable();
}

impl Dfa {
    fn go(&self, s: u32, b: u8) -> u32 {
        self.next[s as usize * self.width + self.class[b as usize] as usize]
    }

    fn walk(&self, trie: &Trie, start: u32, bits: &mut [u8]) {
        let mut stack = [start; 257];
        let mut i = 0;
        while i < trie.byte.len() {
            let d = trie.depth[i] as usize;
            let s = self.go(stack[d], trie.byte[i]);
            if s == DEAD {
                i = trie.skip[i] as usize;
                continue;
            }
            stack[d + 1] = s;
            for &id in &trie.ids[trie.first[i] as usize..trie.first[i + 1] as usize] {
                bits[id as usize / 8] |= 1 << (id % 8);
            }
            i += 1;
        }
    }

    // one byte for each group of bytes in the range that no edge tells apart
    fn reps(&self, lo: u8, hi: u8) -> impl Iterator<Item = u8> + '_ {
        (lo..=hi).filter(move |&b| b == lo || self.class[b as usize] != self.class[b as usize - 1])
    }

    // the state every plain character leads to, if there is just one
    fn after_text(&self, s: u32) -> Option<u32> {
        let end = self.go(s, b' ');
        let ascii = [(0x20, 0x21), (0x23, 0x5b), (0x5d, 0x7f)];
        if end == DEAD || !ascii.iter().all(|&(lo, hi)| self.reps(lo, hi).all(|b| self.go(s, b) == end)) {
            return None;
        }
        let lead = [
            (0xc2, 0xdf, 0x80, 0xbf, 0),
            (0xe0, 0xe0, 0xa0, 0xbf, 1),
            (0xe1, 0xec, 0x80, 0xbf, 1),
            (0xed, 0xed, 0x80, 0x9f, 1),
            (0xee, 0xef, 0x80, 0xbf, 1),
            (0xf0, 0xf0, 0x90, 0xbf, 2),
            (0xf1, 0xf3, 0x80, 0xbf, 2),
            (0xf4, 0xf4, 0x80, 0x8f, 2),
        ];
        let same = lead.iter().all(|&(a, b, lo, hi, more)| {
            let mut at: Vec<u32> = self.reps(a, b).map(|x| self.go(s, x)).collect();
            for (lo, hi) in std::iter::once((lo, hi)).chain(std::iter::repeat_n((0x80, 0xbf), more)) {
                if at.contains(&DEAD) {
                    return false;
                }
                at = at.iter().flat_map(|&x| self.reps(lo, hi).map(move |y| self.go(x, y))).collect();
                at.sort_unstable();
                at.dedup();
            }
            at == [end]
        });
        same.then_some(end)
    }

    // how many plain characters in a row fit after s, up to the longest token,
    // or None if some characters are treated differently from others
    fn room(&self, mut s: u32) -> Option<usize> {
        let most = self.vocab.plain.len() - 1;
        for n in 0..most {
            match self.after_text(s) {
                Some(t) if t == s => return Some(most),
                Some(t) => s = t,
                None => {
                    let shut = (0x20..=0xff).all(|b| b == b'"' || b == b'\\' || self.go(s, b) == DEAD);
                    return shut.then_some(n);
                }
            }
        }
        Some(most)
    }

    // drop states that cannot reach the end, so a mask never leads into one
    fn prune(&mut self) {
        let n = self.accept.len();
        let mut back = vec![vec![]; n];
        for (i, &t) in self.next.iter().enumerate() {
            if t != DEAD {
                back[t as usize].push(i / self.width);
            }
        }
        let mut live = self.accept.clone();
        let mut todo: Vec<usize> = (0..n).filter(|&s| live[s]).collect();
        while let Some(s) = todo.pop() {
            for &p in &back[s] {
                if !live[p] {
                    live[p] = true;
                    todo.push(p);
                }
            }
        }
        for t in &mut self.next {
            if *t != DEAD && !live[*t as usize] {
                *t = DEAD;
            }
        }
    }
}

#[pymethods]
impl Dfa {
    #[new]
    fn new(
        vocab: &Vocab,
        n: usize,
        eps: Vec<(u32, u32)>,
        edges: Vec<(u32, u8, u8, u32)>,
        start: u32,
        end: u32,
        limit: usize,
    ) -> PyResult<Dfa> {
        // bytes that no edge tells apart share a column
        let mut cut = [false; 257];
        for &(_, lo, hi, _) in &edges {
            cut[lo as usize] = true;
            cut[hi as usize + 1] = true;
        }
        let mut class = [0u8; 256];
        let mut rep = vec![0u8];
        for b in 1..256 {
            if cut[b] {
                rep.push(b as u8);
            }
            class[b] = (rep.len() - 1) as u8;
        }

        let mut eps_of = vec![vec![]; n];
        for (a, b) in eps {
            eps_of[a as usize].push(b);
        }
        let mut edges_of = vec![vec![]; n];
        for (a, lo, hi, b) in edges {
            edges_of[a as usize].push((lo, hi, b));
        }

        let width = rep.len();
        let mut seen = vec![false; n];
        let mut first = vec![start];
        closure(&mut first, &eps_of, &mut seen);
        let mut index = HashMap::from([(first.clone(), 0u32)]);
        let mut sets = vec![first];
        let mut targets = vec![vec![]; width];
        let mut used = vec![];
        let mut next = vec![];
        let mut accept = vec![];
        let mut i = 0;
        while i < sets.len() {
            accept.push(sets[i].binary_search(&end).is_ok());
            for &from in &sets[i] {
                for &(lo, hi, to) in &edges_of[from as usize] {
                    for c in class[lo as usize]..=class[hi as usize] {
                        if targets[c as usize].is_empty() {
                            used.push(c as usize);
                        }
                        targets[c as usize].push(to);
                    }
                }
            }
            let row = next.len();
            next.resize(row + width, DEAD);
            for c in used.drain(..) {
                let mut to = std::mem::take(&mut targets[c]);
                to.sort_unstable();
                to.dedup();
                closure(&mut to, &eps_of, &mut seen);
                next[row + c] = *index.entry(to).or_insert_with_key(|k| {
                    sets.push(k.clone());
                    sets.len() as u32 - 1
                });
            }
            i += 1;
            if sets.len() > limit {
                return Err(PyValueError::new_err(format!("schema needs more than {limit} states")));
            }
        }
        let mut dfa = Dfa { vocab: vocab.0.clone(), class, width, next, accept, masks: HashMap::new() };
        dfa.prune();
        Ok(dfa)
    }

    // packed bits, lowest bit first
    fn mask<'py>(&mut self, py: Python<'py>, state: u32) -> Bound<'py, PyBytes> {
        if let Some(m) = self.masks.get(&state) {
            return m.bind(py).clone();
        }
        let v = self.vocab.clone();
        let mut bits;
        if let Some(n) = self.room(state).filter(|&n| n > 0) {
            bits = v.plain[n].clone();
            self.walk(&v.rest, state, &mut bits);
        } else {
            bits = vec![0u8; v.toks.len().div_ceil(8)];
            self.walk(&v.trie, state, &mut bits);
        }
        if self.accept[state as usize] {
            bits[v.eos as usize / 8] |= 1 << (v.eos % 8);
        }
        let m = PyBytes::new(py, &bits);
        self.masks.insert(state, m.clone().unbind());
        m
    }

    fn step(&self, state: u32, tok: usize) -> Option<u32> {
        let t = self.vocab.toks.get(tok).filter(|t| !t.is_empty())?;
        self.step_bytes(state, t)
    }

    fn step_bytes(&self, state: u32, data: &[u8]) -> Option<u32> {
        let mut s = state;
        for &b in data {
            s = self.go(s, b);
            if s == DEAD {
                return None;
            }
        }
        Some(s)
    }

    fn done(&self, state: u32) -> bool {
        self.accept[state as usize]
    }

    // shortest bytes that finish the document, used when the token budget runs out
    fn finish<'py>(&self, py: Python<'py>, state: u32) -> Option<Bound<'py, PyBytes>> {
        let mut from = HashMap::from([(state, (state, 0u8))]);
        let mut todo = VecDeque::from([state]);
        while let Some(mut s) = todo.pop_front() {
            if self.accept[s as usize] {
                let mut out = vec![];
                while s != state {
                    let (p, b) = from[&s];
                    out.push(b);
                    s = p;
                }
                out.reverse();
                return Some(PyBytes::new(py, &out));
            }
            for b in 0..=255 {
                let t = self.go(s, b);
                if t != DEAD && !from.contains_key(&t) {
                    from.insert(t, (s, b));
                    todo.push_back(t);
                }
            }
        }
        None
    }

    fn clear(&mut self) {
        self.masks.clear();
    }

    #[getter]
    fn size(&self) -> usize {
        self.accept.len()
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Vocab>()?;
    m.add_class::<Dfa>()
}
