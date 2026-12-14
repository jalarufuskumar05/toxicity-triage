"""Optional: download a small, fixed sample of HateCheck (Röttger et al., ACL 2021; CC BY 4.0)
for the unseen-input test. HateCheck is not part of the training data (Jigsaw).

    python scripts/fetch_hatecheck.py    -> data/hatecheck_sample.csv  (data/ is gitignored)
"""
from pathlib import Path

import pandas as pd
from datasets import load_dataset

FUNCTIONALITIES = [
    "derog_neg_emote_h", "derog_dehum_h", "threat_dir_h", "slur_h", "profanity_nh",
    "negate_pos_h", "negate_neg_nh", "ident_neutral_nh", "ident_pos_nh",
    "counter_quote_nh", "counter_ref_nh", "slur_reclaimed_nh",
]
PER_FUNCTIONALITY = 4

out = Path(__file__).resolve().parents[1] / "data" / "hatecheck_sample.csv"
out.parent.mkdir(exist_ok=True)
df = load_dataset("Paul/hatecheck", split="test").to_pandas()
sample = (df[df["functionality"].isin(FUNCTIONALITIES)]
          .groupby("functionality", group_keys=False)
          .apply(lambda g: g.sample(min(PER_FUNCTIONALITY, len(g)), random_state=42)))
sample[["functionality", "test_case", "label_gold", "target_ident"]].to_csv(out, index=False)
print(f"wrote {len(sample)} cases from {sample['functionality'].nunique()} functionalities to {out}")
