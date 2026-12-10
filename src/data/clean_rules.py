"""Step 4 cleaning rules: pure functions that return polars expressions.

Each rule is linked to a Step-3 audit finding (reports/audit/audit_findings.md):
  a) parse_user        user@domain -> user_name, domain. Splits on the FIRST "@" and strips extra leading "@"
                       ("U5474@@win.alnl.gov"). Domain "?" or empty or missing -> UNKNOWN_DOMAIN (~7.8M "C123$@?").
  b) user_category     MACHINE / USER / ANONYMOUS / SYSTEM / LOCAL_SERVICE / NETWORK_SERVICE / OTHER
  c) auth_type_clean   17 truncated MICROSOFT_AUTH* variants -> MICROSOFT_AUTHENTICATION_PACKAGE_V1_0; null -> "NULL"
  d) null_to_category  structural nulls (logon_type, auth_type, ...) -> "NULL" (never imputed)
  e) port_is_anon / port_num   anonymised "N..." ports vs numeric ports
  f) hour / day        time // 3600 (int32), time // 86400 (int16)
  g) is_self_loop      src_comp == dst_comp (auth)

`change_counts_exprs` returns aggregation expressions that count how many values each rule changes.
"""
from __future__ import annotations

import polars as pl

NULL = "NULL"
UNKNOWN_DOMAIN = "UNKNOWN_DOMAIN"
MS_PACKAGE = "MICROSOFT_AUTHENTICATION_PACKAGE_V1_0"
MS_PREFIX = "MICROSOFT_AUTH"
ANON_PREFIX = "N"
USER_CATEGORIES = ["MACHINE", "USER", "ANONYMOUS", "SYSTEM", "LOCAL_SERVICE", "NETWORK_SERVICE", "OTHER"]
SPECIAL_USERS = {"ANONYMOUS LOGON": "ANONYMOUS", "SYSTEM": "SYSTEM",
                 "LOCAL SERVICE": "LOCAL_SERVICE", "NETWORK SERVICE": "NETWORK_SERVICE"}


# --------------------------------------------------------------------------- a) user@domain
def _parts(col: str) -> pl.Expr:
    return pl.col(col).str.splitn("@", 2)


def user_name(col: str) -> pl.Expr:
    """Part before the first '@' ("NULL" if the field itself is null)."""
    return _parts(col).struct.field("field_0").fill_null(NULL)


def domain_raw(col: str) -> pl.Expr:
    """Part after the first '@' exactly as written (null if there is no '@')."""
    return _parts(col).struct.field("field_1")


def domain(col: str) -> pl.Expr:
    """Cleaned domain: leading '@' stripped; '?', '' or missing -> UNKNOWN_DOMAIN."""
    d = domain_raw(col).str.strip_chars_start("@")
    return (pl.when(d.is_null() | (d == "") | (d == "?")).then(pl.lit(UNKNOWN_DOMAIN)).otherwise(d))


def userdom(col: str) -> pl.Expr:
    """Original full string, kept losslessly ("NULL" if null)."""
    return pl.col(col).fill_null(NULL)


# --------------------------------------------------------------------------- b) category
def user_category(name: pl.Expr) -> pl.Expr:
    expr = pl.when(name.str.ends_with("$")).then(pl.lit("MACHINE"))
    expr = expr.when(name.str.contains(r"^U\d+$")).then(pl.lit("USER"))
    for raw, cat in SPECIAL_USERS.items():
        expr = expr.when(name == raw).then(pl.lit(cat))
    return expr.otherwise(pl.lit("OTHER"))


# --------------------------------------------------------------------------- c) d) categorical
def auth_type_clean(col: str = "auth_type") -> pl.Expr:
    c = pl.col(col)
    return (pl.when(c.is_null()).then(pl.lit(NULL))
            .when(c.str.starts_with(MS_PREFIX)).then(pl.lit(MS_PACKAGE))
            .otherwise(c))


def null_to_category(col: str) -> pl.Expr:
    return pl.col(col).fill_null(NULL)


# --------------------------------------------------------------------------- e) ports
def port_str(col: str) -> pl.Expr:
    return pl.col(col).fill_null(NULL)


def port_is_anon(col: str) -> pl.Expr:
    return pl.col(col).str.starts_with(ANON_PREFIX).fill_null(False)


def port_num(col: str) -> pl.Expr:
    c = pl.col(col)
    return (pl.when(c.str.starts_with(ANON_PREFIX) | c.is_null()).then(pl.lit(-1))
            .otherwise(c.cast(pl.Int32, strict=False).fill_null(-1))).cast(pl.Int32)


# --------------------------------------------------------------------------- f) g)
def hour(col: str = "time") -> pl.Expr:
    return (pl.col(col) // 3600).cast(pl.Int32)


def day(col: str = "time") -> pl.Expr:
    return (pl.col(col) // 86400).cast(pl.Int16)


def is_self_loop(src: str = "src_comp", dst: str = "dst_comp") -> pl.Expr:
    return (pl.col(src) == pl.col(dst)).fill_null(False)


# --------------------------------------------------------------------------- per-source cleaning
USER_COLS = {"auth": ["src_user", "dst_user"], "proc": ["user"], "redteam": ["user"]}
NULLCAT_COLS = {"auth": ["logon_type", "auth_orient", "outcome"], "proc": ["start_end", "proc_name"], "flows": ["protocol"]}
PORT_COLS = {"flows": ["src_port", "dst_port"]}


def clean_exprs(source: str) -> list[pl.Expr]:
    """All derived/cleaned columns for a source (string level, before ID encoding)."""
    ex = [hour().alias("hour"), day().alias("day")]
    for c in USER_COLS.get(source, []):
        name = user_name(c)
        ex += [userdom(c).alias(f"{c}_full"), name.alias(f"{c}_name"), domain(c).alias(f"{c}_domain"),
               user_category(name).alias(f"{c}_cat")]
    if source == "auth":
        ex += [auth_type_clean().alias("auth_type_c"), is_self_loop().alias("is_self_loop")]
    for c in NULLCAT_COLS.get(source, []):
        ex.append(null_to_category(c).alias(f"{c}_c"))
    for c in PORT_COLS.get(source, []):
        ex += [port_str(c).alias(f"{c}_c"), port_is_anon(c).alias(f"{c}_is_anon"), port_num(c).alias(f"{c}_num")]
    return ex


def change_counts_exprs(source: str) -> list[pl.Expr]:
    """Aggregations counting how many values each rule changes (or flags) in one frame."""
    ex = []
    for c in USER_COLS.get(source, []):
        dr = domain_raw(c)
        ex += [
            (dr == "?").sum().alias(f"{c}.domain_question_mark->UNKNOWN_DOMAIN"),
            (dr == "").sum().alias(f"{c}.domain_empty->UNKNOWN_DOMAIN"),
            dr.is_null().and_(pl.col(c).is_not_null()).sum().alias(f"{c}.no_at_sign->UNKNOWN_DOMAIN"),
            dr.str.starts_with("@").sum().alias(f"{c}.leading_at_stripped"),
            pl.col(c).is_null().sum().alias(f"{c}.null->NULL"),
        ]
        for cat in ("OTHER",):
            ex.append((user_category(user_name(c)) == cat).sum().alias(f"{c}.category_{cat}"))
    if source == "auth":
        a = pl.col("auth_type")
        ex += [(a.str.starts_with(MS_PREFIX) & (a != MS_PACKAGE)).sum().alias("auth_type.truncated->MS_PACKAGE"),
               a.is_null().sum().alias("auth_type.null->NULL"),
               is_self_loop().sum().alias("is_self_loop.flagged_true")]
    for c in NULLCAT_COLS.get(source, []):
        ex.append(pl.col(c).is_null().sum().alias(f"{c}.null->NULL"))
    for c in PORT_COLS.get(source, []):
        ex += [port_is_anon(c).sum().alias(f"{c}.anonymised(flag)"), pl.col(c).is_null().sum().alias(f"{c}.null->NULL")]
    return ex
