"""Offline: rescore QPT output with every match_all fallback (and error) replaced by plain match on the question.

  python policy_offline.py results/qwen3-8b.jsonl results/gemma-3-12b.jsonl
"""
import json, random, sys
from pathlib import Path


def ci(diffs_by_q, B=2000):
    qs = list(diffs_by_q); rng = random.Random(0); means = []
    for _ in range(B):
        s = [d for q in (rng.choice(qs) for _ in qs) for d in diffs_by_q[q]]
        means.append(sum(s) / len(s))
    means.sort(); return means[int(.025*B)], means[int(.975*B)]


print("| run | variant | group | QPT as shipped | + lexical fallback | vs plain match (95% CI) |\n|---|---|---|---:|---:|---:|")
for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    for v in ("a_default", "c_keep_wording"):
        for g, sel in (("JA+ZH", lambda r: r["lang"] != "en"), ("EN", lambda r: r["lang"] == "en")):
            rs = [r for r in rows if r["variant"] == v and sel(r)]
            if not rs:
                continue
            pol = [r["baseline_ndcg"] if (r.get("fallback") or "error" in r) else r["ndcg"] for r in rs]
            d = {}
            for r, p in zip(rs, pol): d.setdefault((r["lang"][:2], r["qid"]), []).append(p - r["baseline_ndcg"])
            lo, hi = ci(d); m = sum(x for v_ in d.values() for x in v_) / len(rs)
            print(f"| {Path(path).stem} | {v[0]} | {g} | {sum(r['ndcg'] for r in rs)/len(rs):.3f} | {sum(pol)/len(rs):.3f} | {m:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
