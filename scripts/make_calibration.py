"""Build the Polish calibration text for importance-matrix (imatrix) GGUF quantization.

Source: Polish Wikipedia (wikimedia/wikipedia, dump 20231101.pl), a general-domain corpus
deliberately disjoint from the evaluation tasks (PolEmo2.0 reviews, CBD tweets), so that the
quantization is not tuned to the test domain. Deterministic: pinned dataset revision, fixed
shard, fixed seed.

    python scripts/make_calibration.py            # -> data/calibration_pl_wiki.txt (+ .json)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

REPO = "wikimedia/wikipedia"
REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
SHARD = "20231101.pl/train-00005-of-00006.parquet"


def clip(text: str, max_chars: int) -> str:
    """First paragraphs of an article, cut at the last sentence end before ``max_chars``."""
    text = re.sub(r"\n{3,}", "\n\n", text.strip())[:max_chars]
    end = max(text.rfind(". "), text.rfind(".\n"))
    return text[: end + 1] if end > max_chars // 2 else text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="data/calibration_pl_wiki.txt")
    ap.add_argument("--articles", type=int, default=300)
    ap.add_argument("--min-chars", type=int, default=2000)
    ap.add_argument("--max-chars", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import pandas as pd
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPO, SHARD, repo_type="dataset", revision=REVISION)
    df = pd.read_parquet(path, columns=["id", "title", "text"])
    df = df[df["text"].str.len() >= args.min_chars].sort_values("id", kind="stable")
    idx = random.Random(args.seed).sample(range(len(df)), args.articles)
    rows = df.iloc[sorted(idx)]
    body = "\n\n".join(f"{r.title}\n\n{clip(r.text, args.max_chars)}" for r in rows.itertuples()) + "\n"

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(body, encoding="utf-8")
    meta = {"source": REPO, "revision": REVISION, "shard": SHARD, "seed": args.seed,
            "articles": args.articles, "min_chars": args.min_chars, "max_chars": args.max_chars,
            "chars": len(body), "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
            "article_ids": rows["id"].tolist()}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{out}: {args.articles} articles, {len(body):,} chars, sha256 {meta['sha256'][:12]}")


if __name__ == "__main__":
    main()
