"""fwe_fetch.py ROOT --n_shards N --seed S --ahead K  (27 Dec 2026, sh51)

Downloads karpathy/fineweb-edu-100B-gpt2-token-shards train shards just ahead of training and deletes them once used.
 * ROOT/order.json (written once, then reused): a seeded random order of the 1,001 train shards (ids 1..1001); the first N
   are the run's.  The val shard (000000) is never used.
 * keeps at most K shards on disk that are downloaded but not yet consumed (consumed = listed in ROOT/consumed.txt,
   written by fwe_stream.FweStream);
 * deletes, by explicit file name, shards listed in ROOT/deletable.txt (fwe_stream writes there only after a checkpoint
   holding a later stream state was saved, so a resume always finds its shards);
 * downloads to NAME.part, checks the header (magic 20240520, version 1, 100M-ish tokens) and the file size, then renames;
 * logs to ROOT/fetch.log; exits once all N shards are consumed and deleted.
No token is needed (public dataset).  Plain HTTPS with retries (resumes a .part with a Range request).
"""
import os, sys, json, time, argparse, urllib.request, urllib.error
import numpy as np

URL = "https://huggingface.co/datasets/karpathy/fineweb-edu-100B-gpt2-token-shards/resolve/main/{}"
NTRAIN = 1001          # edu_fineweb_train_000001 .. 001001 (HF listing 27 Dec 2026)


def shard_name(i):
    return f"edu_fineweb_train_{int(i):06d}.bin"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--n_shards", type=int, default=205)
    ap.add_argument("--seed", type=int, default=20261227)
    ap.add_argument("--ahead", type=int, default=8)
    ap.add_argument("--poll", type=float, default=20.0)
    a = ap.parse_args()
    os.makedirs(a.root, exist_ok=True)
    logf = open(os.path.join(a.root, "fetch.log"), "a")

    def log(msg):
        try:
            logf.write(time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + msg + "\n"); logf.flush()
        except OSError:                                          # review fix: a full disk must not kill the fetcher
            pass

    op = os.path.join(a.root, "order.json")
    if os.path.exists(op):
        order = json.load(open(op))
        assert order["seed"] == a.seed and order["n_shards"] == a.n_shards, f"order.json has seed {order['seed']} n {order['n_shards']}"
    else:
        perm = np.random.default_rng(a.seed).permutation(np.arange(1, NTRAIN + 1))[:a.n_shards]
        order = dict(seed=a.seed, n_shards=a.n_shards, shards=[int(x) for x in perm])
        json.dump(order, open(op + ".tmp", "w")); os.replace(op + ".tmp", op)
    names = [shard_name(s) for s in order["shards"]]
    log(f"fetch start pid {os.getpid()}: {len(names)} shards, ahead {a.ahead}")

    def listed(fn):
        p = os.path.join(a.root, fn)
        return set(open(p).read().split()) if os.path.exists(p) else set()

    done_dl = set()
    while True:
        consumed, deletable = listed("consumed.txt"), listed("deletable.txt")
        consumed |= deletable                                    # review fix: deletable implies consumed (never re-download it)
        for n in names:                                          # delete used shards, by name
            p = os.path.join(a.root, n)
            if n in deletable and os.path.exists(p):
                os.remove(p); log(f"deleted {n}")
        present = [n for n in names if os.path.exists(os.path.join(a.root, n))]
        pending = [n for n in present if n not in consumed]
        if all(n in consumed for n in names) and not present:
            log("all shards consumed and deleted; exit"); return
        need = [n for n in names if n not in consumed][:a.ahead]  # review fix: the next K shards the stream will ask for
        todo = [n for n in need if n not in present]
        if not todo:
            time.sleep(a.poll); continue
        n = todo[0]
        try:
            t0 = time.time(); nb = download(n, a.root)
            log(f"downloaded {n}: {nb} bytes in {time.time() - t0:.0f}s ({nb / max(1e-9, time.time() - t0) / 1e6:.1f} MB/s)")
        except Exception as ex:
            log(f"download {n} failed: {ex!r}; retry in 60 s"); time.sleep(60)


def download(name, root, tries=8):
    dst = os.path.join(root, name); part = dst + ".part"
    for k in range(tries):
        try:
            if os.path.exists(part):                             # review fix: killed between the last write and the rename
                try:
                    check(part); os.replace(part, dst); return os.path.getsize(dst)
                except (ValueError, ShortFile):
                    pass
            have = os.path.getsize(part) if os.path.exists(part) else 0
            req = urllib.request.Request(URL.format(name), headers={"User-Agent": "fwe-fetch/1"} | ({"Range": f"bytes={have}-"} if have else {}))
            with urllib.request.urlopen(req, timeout=120) as u:
                if have and u.status != 206:                     # server ignored the range: start over
                    have = 0
                with open(part, "ab" if have else "wb") as f:
                    while True:
                        b = u.read(1 << 22)
                        if not b: break
                        f.write(b)
            check(part)
            os.replace(part, dst)
            return os.path.getsize(dst)
        except ShortFile:                                        # review fix: connection closed early: keep the part, resume
            if k == tries - 1: raise
            time.sleep(min(300, 15 * 2 ** k))
        except ValueError:                                       # bad file: start over
            if os.path.exists(part): os.remove(part)
            if k == tries - 1: raise
        except urllib.error.HTTPError as ex:
            if ex.code == 416 and os.path.exists(part): os.remove(part)   # range past the end: the part is unusable
            if k == tries - 1: raise
            time.sleep(min(300, 15 * 2 ** k))
        except Exception:
            if k == tries - 1: raise
            time.sleep(min(300, 15 * 2 ** k))


class ShortFile(Exception):
    pass


def check(path):
    h = np.fromfile(path, dtype=np.int32, count=256)
    if len(h) < 256 or h[0] != 20240520 or h[1] != 1:
        raise ValueError(f"{path}: bad header")
    n = int(h[2])
    if 1_000_000 <= n <= 110_000_000 and os.path.getsize(path) < 1024 + 2 * n:
        raise ShortFile(f"{path}: {os.path.getsize(path)} of {1024 + 2 * n} bytes")
    if not (1_000_000 <= n <= 110_000_000) or os.path.getsize(path) != 1024 + 2 * n:
        raise ValueError(f"{path}: size {os.path.getsize(path)} vs header {n} tokens")


if __name__ == "__main__":
    main()
