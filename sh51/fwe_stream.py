"""fwe_stream.py (27 Dec 2026, sh51) -- packed 1,024-token windows from FineWeb-Edu 100B, every token used once.

User: "draw from the 100b token fine web edu so it doesn't see the same token multiple time. but don't upload that much data
pls, just what is needed for the 20 billion token run. and split data so it make the full 1k context window."

Source: karpathy/fineweb-edu-100B-gpt2-token-shards (llm.c format: 256 int32 header [20240520, 1, ntok, ...] then ntok
uint16 GPT-2 tokens; every document is [EOT] + its tokens; documents run across shard boundaries).  Shards are downloaded
just ahead of training by fwe_fetch.py into ROOT (order in ROOT/order.json) and deleted after use.

Per shard, in a background thread:
  1. documents that also occur in our held-out set (the first 10M tokens of /data/shard_0000.npy: every doc of
     /data/docindex.npz in shard 0 that ends before token 10,000,000) are DROPPED.  A document is matched by a 64-bit
     hash of its first 64 content tokens and its length (content = after the EOT, up to the next EOT);
  2. the rest is one stream, cut into consecutive windows of T+1 tokens with stride T (every token is an input exactly
     once; the last < T tokens of a shard are not used);
  3. the shard's windows are taken in a seeded random order.
Windows of `nopen` open shards are interleaved (window i of a batch comes from open shard (rr + i) mod nopen), so a batch
mixes 4 shards.  When an open shard runs out it is written to ROOT/consumed.txt and the next shard of the order opens.

Deletion safety: a shard named in consumed.txt is NOT deleted by fwe_fetch.py until the trainer calls
`checkpointed()` after a successful checkpoint save (which appends every shard consumed so far to ROOT/deletable.txt):
a resume from the last checkpoint then always finds its shards on disk.

Resume: `state()` -> small JSON-able dict; FweStream(..., state=that) continues with exactly the same windows.
"""
import os, json, time, threading, hashlib
import numpy as np
import torch

EOT = 50256
MAGIC, VERSION = 20240520, 1
HLEN = 64                                     # tokens hashed per document


def shard_name(i):
    return f"edu_fineweb_train_{int(i):06d}.bin"


def read_shard(path):
    h = np.fromfile(path, dtype=np.int32, count=256)
    if h[0] != MAGIC or h[1] != VERSION:
        raise ValueError(f"{path}: bad header {h[:3]}")
    n = int(h[2])
    t = np.fromfile(path, dtype=np.uint16, offset=1024)
    if len(t) != n:
        raise ValueError(f"{path}: {len(t)} tokens, header says {n}")
    return t


_PW = None


def _powers():
    global _PW
    if _PW is None:
        rng = np.random.default_rng(1234567)
        _PW = rng.integers(1, 2**63, size=HLEN, dtype=np.int64).astype(np.uint64) | np.uint64(1)
    return _PW


def doc_hashes(tok, starts, lens):
    """64-bit keys of documents: content tok[starts : starts+lens]; first HLEN tokens (zero-padded past the doc) and length."""
    pw = _powers()
    n = len(starts)
    if n == 0:
        return np.zeros(0, dtype=np.uint64)
    pad = np.concatenate([tok, np.zeros(HLEN, dtype=tok.dtype)])
    idx = starts[:, None] + np.arange(HLEN)[None, :]
    M = pad[idx].astype(np.uint64)
    M[np.arange(HLEN)[None, :] >= lens[:, None]] = 0          # nothing past the document's end
    with np.errstate(over="ignore"):
        h = (M * pw[None, :]).sum(axis=1, dtype=np.uint64)
        h ^= lens.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    return h


_HELD = {}


def heldout_keys(heldout_npy="/data/shard_0000.npy", heldout_tokens=10_000_000, docindex=None):
    k = (heldout_npy, heldout_tokens)
    if k in _HELD:
        return _HELD[k]
    a = np.load(heldout_npy, mmap_mode="r")
    a = np.asarray(a[:heldout_tokens + 1])
    di = docindex or os.path.join(os.path.dirname(heldout_npy), "docindex.npz")
    if os.path.exists(di):
        z = np.load(di)
        sel = (z["shard"] == 0) & (z["start"] + z["length"] <= heldout_tokens)
        st, ln = z["start"][sel].astype(np.int64), z["length"][sel].astype(np.int64)
    else:                                                       # fall back to EOT scanning
        e = np.flatnonzero(a[:heldout_tokens] == EOT)
        st = e[:-1] + 1; ln = np.diff(e) - 1
    keep = ln > 0
    keys = np.unique(doc_hashes(a, st[keep], ln[keep]))
    _HELD[k] = keys
    return keys


def prepare_shard(path, held, T, seed, sid):
    """-> (windows array view base, n_windows, perm, stats).  base is the de-duplicated token stream."""
    t = read_shard(path)
    e = np.flatnonzero(t == EOT).astype(np.int64)
    stats = dict(tokens=int(len(t)), docs=int(len(e)))
    if len(e):
        starts = e + 1
        ends = np.append(e[1:], len(t))
        lens = ends - starts
        full = np.ones(len(e), dtype=bool); full[-1] = False     # the last doc runs into the next shard: never matched
        drop = np.zeros(len(e), dtype=bool)
        h = doc_hashes(t, starts, lens)
        drop[full] = np.isin(h[full], held)
        stats["dropped_docs"] = int(drop.sum())
        if drop.any():
            keep_tok = np.ones(len(t), dtype=bool)
            # a dropped doc removes its EOT and its content: [e, end)
            d0, d1 = e[drop], ends[drop]
            cover = np.zeros(len(t) + 1, dtype=np.int32)
            np.add.at(cover, d0, 1); np.add.at(cover, d1, -1)
            keep_tok = np.cumsum(cover[:-1]) == 0
            t = t[keep_tok]
        stats["dropped_tokens"] = int(stats["tokens"] - len(t))
    else:
        stats["dropped_docs"] = 0; stats["dropped_tokens"] = 0
    nw = (len(t) - 1) // T
    perm = np.random.default_rng([int(seed), int(sid)]).permutation(nw).astype(np.int64)
    stats["windows"] = int(nw); stats["unused_tail"] = int(len(t) - nw * T - 1)
    return t, nw, perm, stats


class _Open:
    __slots__ = ("sid", "tok", "nw", "perm", "pos", "stats")

    def __init__(self, sid, tok, nw, perm, pos, stats):
        self.sid, self.tok, self.nw, self.perm, self.pos, self.stats = sid, tok, nw, perm, pos, stats


class FweStream:
    def __init__(self, root, T=1024, seed=20261227, nopen=4, heldout_npy="/data/shard_0000.npy", heldout_tokens=10_000_000,
                 state=None, wait_warn=600, log=print, books=True):
        self.root, self.T, self.seed, self.nopen, self.log = root, int(T), int(seed), int(nopen), log
        self.wait_warn = wait_warn
        order = json.load(open(os.path.join(root, "order.json")))
        self.order = [int(x) for x in order["shards"]]
        self.held = heldout_keys(heldout_npy, heldout_tokens)
        self.lock = threading.Lock()
        self.ready = {}                       # order index -> prepared tuple
        self.consumed = []                    # shard ids consumed since start (also in consumed.txt)
        self._cons_marked = 0
        self.rr = 0
        self.trace = None                     # test hook: list of (shard, window) when set
        if state is not None:                 # review: check the state BEFORE touching the books
            assert int(state["seed"]) == self.seed and int(state["T"]) == self.T, "state from another seed / T"
        if books:                             # review: only the trainer owns the books (probes pass books=False)
            if state is not None:
                self.next_idx = int(state["next_idx"])
                self._sync_books(keep=[int(d["shard"]) for d in state["open"]])
            else:
                self.next_idx = 0
                self._sync_books(keep=[])
        if state is None:
            self.next_idx = 0
            self.open = []
            for _ in range(self.nopen):
                o = self._open_next(pos=0)
                if o is None: break
                self.open.append(o)
        else:
            assert int(state["seed"]) == self.seed and int(state["T"]) == self.T, "state from another seed / T"
            self.rr = int(state["rr"]); self.next_idx = int(state["next_idx"])
            self.open = []
            for d in state["open"]:
                o = self._prepare_sid(int(d["shard"]))
                o.pos = int(d["pos"])
                self.open.append(o)
        self._stop = False
        self._th = threading.Thread(target=self._prefetch, daemon=True)
        self._th.start()

    def _sync_books(self, keep):
        """gqa57 review fix (27 Dec 2026): rewrite consumed.txt / deletable.txt from THIS stream's position, so that a fresh
        start, a resume on a new disk (files lost) or a rollback to an older checkpoint (its shards already marked and
        deleted) never waits forever: the shards before next_idx that are not open are consumed and deletable, everything
        else is wanted again (the fetcher re-downloads any wanted shard that is missing).  Atomic replace: the fetcher reads
        these files concurrently."""
        done = [sid for sid in self.order[:self.next_idx] if sid not in set(keep)]
        for fn in ("consumed.txt", "deletable.txt"):
            p = os.path.join(self.root, fn); tmp = p + ".tmp"
            with open(tmp, "w") as f:
                f.write("".join(shard_name(sid) + "\n" for sid in done))
            os.replace(tmp, p)
        self.consumed = []; self._cons_marked = 0
        self.log(f"fwe_stream: books rewritten from the stream position: {len(done)} shards done, {len(keep)} open, next #{self.next_idx}")

    # ---- shard preparation -------------------------------------------------
    def _path(self, sid):
        return os.path.join(self.root, shard_name(sid))

    def _wait_file(self, sid):
        p = self._path(sid); t0 = time.time(); warned = False; last = 0.0
        while not os.path.exists(p):
            now = time.time()
            if now - last > 60:
                self.log(f"fwe_stream: waiting for {shard_name(sid)} (not downloaded yet, {now - t0:.0f}s)"); last = now
            if not warned and now - t0 > self.wait_warn:
                self.log(f"fwe_stream: WARNING {shard_name(sid)} missing for {now - t0:.0f}s -- is fwe_fetch.py running?"); warned = True
            time.sleep(2)
        return p

    def _prepare_sid(self, sid):
        tok, nw, perm, st = prepare_shard(self._wait_file(sid), self.held, self.T, self.seed, sid)
        return _Open(sid, tok, nw, perm, 0, st)

    def _prefetch(self):
        while not self._stop:
            with self.lock:
                want = [i for i in range(self.next_idx, min(self.next_idx + 2, len(self.order))) if i not in self.ready]
            if not want:
                time.sleep(0.5); continue
            i = want[0]
            try:
                o = self._prepare_sid(self.order[i])
            except Exception as ex:                       # corrupt file etc.: report, retry later
                self.log(f"fwe_stream: prepare {shard_name(self.order[i])} failed: {ex}"); time.sleep(10); continue
            with self.lock:
                if i >= self.next_idx:
                    self.ready[i] = o

    def _open_next(self, pos=0):
        if self.next_idx >= len(self.order):
            return None
        i = self.next_idx
        with self.lock:
            o = self.ready.pop(i, None)
            for k in [k for k in self.ready if k <= i]:       # review fix: a shard the prefetcher finished late is never used
                del self.ready[k]
        if o is None:
            o = self._prepare_sid(self.order[i])
        self.next_idx = i + 1
        o.pos = pos
        s = o.stats
        self.log(f"fwe_stream: open {shard_name(o.sid)} (#{i}): {s['windows']} windows, dropped {s['dropped_docs']} held-out docs "
                 f"({s['dropped_tokens']} tokens)")
        return o

    # ---- batches ---------------------------------------------------------
    def batch(self, n):
        out = np.empty((n, self.T + 1), dtype=np.int64)
        i = 0
        while i < n:
            if not self.open:
                raise StopIteration("fwe_stream: all shards of the order used")
            k = self.rr % len(self.open)
            o = self.open[k]
            w = int(o.perm[o.pos])
            if self.trace is not None: self.trace.append((o.sid, w))
            out[i] = o.tok[w * self.T: w * self.T + self.T + 1]
            o.pos += 1; i += 1
            if o.pos >= o.nw:                             # shard used up
                self._mark_consumed(o.sid)
                nx = self._open_next(0)
                if nx is None:
                    self.open.pop(k)
                    self.rr = k                           # next window from the shard that slid into slot k
                    continue
                self.open[k] = nx
            self.rr = (k + 1) % max(1, len(self.open))
        return torch.from_numpy(out)

    def _mark_consumed(self, sid):
        self.consumed.append(sid)
        with open(os.path.join(self.root, "consumed.txt"), "a") as f:
            f.write(shard_name(sid) + "\n")
        self.log(f"fwe_stream: consumed {shard_name(sid)}")

    def checkpointed(self):
        """Call after a checkpoint (holding state()) is safely written: shards consumed before it may now be deleted."""
        new = self.consumed[self._cons_marked:]
        if new:
            with open(os.path.join(self.root, "deletable.txt"), "a") as f:
                for sid in new:
                    f.write(shard_name(sid) + "\n")
        self._cons_marked = len(self.consumed)

    def state(self):
        return dict(seed=self.seed, T=self.T, rr=self.rr, next_idx=self.next_idx,
                    open=[dict(shard=o.sid, pos=o.pos) for o in self.open])

    def close(self):
        self._stop = True
