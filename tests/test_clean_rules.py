"""Unit tests for src/data/clean_rules.py (run: pytest tests/)."""
import sys
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import clean_rules as R  # noqa: E402


def apply(values, *exprs, col="u", dtype=pl.String):
    df = pl.DataFrame({col: pl.Series(values, dtype=dtype)})
    return df.select(*exprs)


# ----------------------------------------------------------------------- a) user@domain
@pytest.mark.parametrize("raw,name,dom", [
    ("U5474@@win.alnl.gov", "U5474", "win.alnl.gov"),        # double @ -> stripped
    ("C123$@?", "C123$", R.UNKNOWN_DOMAIN),                  # literal ? domain
    ("ANONYMOUS LOGON@C586", "ANONYMOUS LOGON", "C586"),     # space in user name
    ("U66@DOM1", "U66", "DOM1"),
    ("SYSTEM@C1020", "SYSTEM", "C1020"),
    ("noat", "noat", R.UNKNOWN_DOMAIN),                      # no @ at all
    ("a@", "a", R.UNKNOWN_DOMAIN),                           # empty domain
    ("x@y@z", "x", "y@z"),                                   # split on FIRST @ only
    (None, R.NULL, R.UNKNOWN_DOMAIN),                        # null field
])
def test_parse_user(raw, name, dom):
    out = apply([raw], R.user_name("u").alias("n"), R.domain("u").alias("d"), R.userdom("u").alias("f"))
    assert out.row(0) == (name, dom, raw if raw is not None else R.NULL)


@pytest.mark.parametrize("name,cat", [
    ("C123$", "MACHINE"), ("U5474", "USER"), ("U1", "USER"), ("ANONYMOUS LOGON", "ANONYMOUS"),
    ("SYSTEM", "SYSTEM"), ("LOCAL SERVICE", "LOCAL_SERVICE"), ("NETWORK SERVICE", "NETWORK_SERVICE"),
    ("U12a", "OTHER"), ("Administrator", "OTHER"), ("u12", "OTHER"), ("NULL", "OTHER"),
])
def test_user_category(name, cat):
    out = apply([name], R.user_category(pl.col("u")).alias("c"))
    assert out.item() == cat


def test_user_category_from_full_string():
    out = apply(["C17693$@DOM1", "ANONYMOUS LOGON@C586", "U5474@@win.alnl.gov"],
                R.user_category(R.user_name("u")).alias("c"))
    assert out["c"].to_list() == ["MACHINE", "ANONYMOUS", "USER"]


# ----------------------------------------------------------------------- c) auth_type
@pytest.mark.parametrize("raw,clean", [
    ("MICROSOFT_AUTHENTICATION_PACKAGE_V1_0", R.MS_PACKAGE),
    ("MICROSOFT_AUTHENTICATION_PACKAG", R.MS_PACKAGE),        # truncated
    ("MICROSOFT_AUTHENTICATI", R.MS_PACKAGE),                 # truncated
    ("MICROSOFT_AUTH", R.MS_PACKAGE),                         # bare prefix
    ("NTLM", "NTLM"), ("Kerberos", "Kerberos"), ("N", "N"),
    ("NETWARE_AUTHENTICATION_PACKAGE_V1_0", "NETWARE_AUTHENTICATION_PACKAGE_V1_0"),  # different package: unchanged
    (None, R.NULL),
])
def test_auth_type(raw, clean):
    assert apply([raw], R.auth_type_clean("u").alias("a")).item() == clean


# ----------------------------------------------------------------------- d) nulls
def test_null_to_category():
    out = apply(["Network", None, "Batch"], R.null_to_category("u").alias("x"))
    assert out["x"].to_list() == ["Network", R.NULL, "Batch"]
    assert out["x"].null_count() == 0


# ----------------------------------------------------------------------- e) ports
@pytest.mark.parametrize("raw,anon,num,s", [
    ("N10451", True, -1, "N10451"), ("80", False, 80, "80"), ("445", False, 445, "445"),
    ("N1", True, -1, "N1"), (None, False, -1, R.NULL),
])
def test_ports(raw, anon, num, s):
    out = apply([raw], R.port_is_anon("u").alias("a"), R.port_num("u").alias("n"), R.port_str("u").alias("s"))
    assert out.row(0) == (anon, num, s)
    assert out.schema["n"] == pl.Int32


# ----------------------------------------------------------------------- f) time
def test_hour_day():
    out = apply([0, 1, 3599, 3600, 86399, 86400, 150885, 5011199], R.hour("u").alias("h"), R.day("u").alias("d"),
                dtype=pl.Int64)
    assert out["h"].to_list() == [0, 0, 0, 1, 23, 24, 41, 1391]
    assert out["d"].to_list() == [0, 0, 0, 0, 0, 1, 1, 57]
    assert out.schema["h"] == pl.Int32 and out.schema["d"] == pl.Int16


# ----------------------------------------------------------------------- g) self-loop
def test_self_loop():
    df = pl.DataFrame({"src_comp": ["C1", "C1", "C2"], "dst_comp": ["C1", "C2", None]})
    assert df.select(R.is_self_loop().alias("s"))["s"].to_list() == [True, False, False]


# ----------------------------------------------------------------------- change counts
def test_change_counts_auth():
    df = pl.DataFrame({
        "time": [1, 2, 3], "src_user": ["C123$@?", "U5474@@win.alnl.gov", "U1@DOM1"],
        "dst_user": ["C123$@?", "U1@DOM1", "U1@DOM1"], "src_comp": ["C1", "C2", "C3"], "dst_comp": ["C1", "C9", "C3"],
        "auth_type": ["MICROSOFT_AUTHENTICATION_PACKAG", None, "NTLM"], "logon_type": [None, "Network", "Network"],
        "auth_orient": ["LogOn", "LogOff", "LogOn"], "outcome": ["Success", "Success", "Fail"]})
    c = df.select(R.change_counts_exprs("auth")).row(0, named=True)
    assert c["src_user.domain_question_mark->UNKNOWN_DOMAIN"] == 1
    assert c["src_user.leading_at_stripped"] == 1
    assert c["dst_user.domain_question_mark->UNKNOWN_DOMAIN"] == 1
    assert c["auth_type.truncated->MS_PACKAGE"] == 1
    assert c["auth_type.null->NULL"] == 1
    assert c["logon_type.null->NULL"] == 1
    assert c["is_self_loop.flagged_true"] == 2
    cleaned = df.select(R.clean_exprs("auth"))
    assert cleaned["src_user_domain"].to_list() == [R.UNKNOWN_DOMAIN, "win.alnl.gov", "DOM1"]
    assert cleaned["auth_type_c"].to_list() == [R.MS_PACKAGE, R.NULL, "NTLM"]
    assert cleaned["logon_type_c"].to_list() == [R.NULL, "Network", "Network"]
