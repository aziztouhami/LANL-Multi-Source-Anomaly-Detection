"""Step 4 reports: auth_type raw->clean mapping and a cleaning-rules table (rule, audit finding, counts).

Inputs: reports/audit/categorical.json (raw auth_type values + counts, Step 3) and
        data/clean/<source>/_SUCCESS.json (rule change counts, Step 4 encode).
Outputs: reports/prep/auth_type_mapping.csv, reports/prep/cleaning_rules.csv

    python src/data/report_rules.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data import clean_rules as R  # noqa: E402
from src.data.prep_utils import CFG, CLEAN_DIR, REPORT_DIR, SOURCES, load_json  # noqa: E402

RULES = [  # (rule id, what it does, audit finding that motivates it, counter-name pattern)
    ("a", "user@domain split on first '@'; extra leading '@' stripped from domain",
     "one value 'U5474@@win.alnl.gov' (audit 2: other_category_users)", "leading_at_stripped"),
    ("a", "domain '?' -> UNKNOWN_DOMAIN", "~7.8M auth values like 'C123$@?' (audit 2: literal '?' domain)",
     "domain_question_mark->UNKNOWN_DOMAIN"),
    ("a", "empty or missing domain -> UNKNOWN_DOMAIN", "defensive (not seen in the audit)", "domain_empty->UNKNOWN_DOMAIN"),
    ("a", "no '@' at all -> UNKNOWN_DOMAIN", "defensive (not seen in the audit)", "no_at_sign->UNKNOWN_DOMAIN"),
    ("b", "user category OTHER (not machine/U<n>/special)", "audit 2: almost all accounts fall into named categories",
     "category_OTHER"),
    ("c", "truncated MICROSOFT_AUTH* -> MICROSOFT_AUTHENTICATION_PACKAGE_V1_0",
     "audit 3: 17 truncated variants of the same package name", "truncated->MS_PACKAGE"),
    ("d", "null -> 'NULL' category (never imputed)", "audit 3: nulls are structural (LogOff / TGS / TGT / AuthMap)",
     "null->NULL"),
    ("e", "port_is_anon flag (+ port_num=-1)", "audit 3: anonymised N-ports are 64% of dst_port values", "anonymised(flag)"),
    ("g", "is_self_loop flag (kept as rows; node feature later)", "audit 3: 56.6% of auth events are self-loops",
     "is_self_loop.flagged_true"),
]


def main() -> None:
    audit = Path(CFG["paths"]["audit_dir"])
    vc = load_json(audit / "categorical.json")["auth"]["value_counts"]["auth_type"]
    raw = pl.DataFrame({"raw_value": [None if r["value"] == "<null>" else r["value"] for r in vc],
                        "events": [r["n"] for r in vc]})
    m = raw.with_columns(R.auth_type_clean("raw_value").alias("clean_value")).with_columns(
        (pl.col("raw_value").fill_null("<null>") != pl.col("clean_value")).alias("changed"),
        pl.col("raw_value").fill_null("<null>"))
    m.write_csv(REPORT_DIR / "auth_type_mapping.csv")
    print(f"auth_type: {m.height} raw values -> {m['clean_value'].n_unique()} clean values; "
          f"{m.filter(pl.col('changed'))['events'].sum():,} events changed")

    rows = []
    for src in SOURCES:
        p = CLEAN_DIR / src / "_SUCCESS.json"
        if not p.exists():
            continue
        st = load_json(p)
        for key, cnt in st["rule_change_counts"].items():
            col, counter = key.split(".", 1)
            rule = next((r for r in RULES if r[3] == counter or (r[3] == "is_self_loop.flagged_true" and key == r[3])), None)
            rows.append({"rule": rule[0] if rule else "?", "source": src, "column": col, "counter": counter,
                         "count": cnt, "share_of_rows": cnt / st["rows"] if st["rows"] else 0.0,
                         "description": rule[1] if rule else "", "audit_finding": rule[2] if rule else ""})
    df = pl.DataFrame(rows).sort("rule", "source", "column")
    df.write_csv(REPORT_DIR / "cleaning_rules.csv")
    with pl.Config(tbl_rows=-1, tbl_width_chars=200, fmt_str_lengths=40):
        print(df.select("rule", "source", "column", "counter", "count", "share_of_rows"))


if __name__ == "__main__":
    main()
