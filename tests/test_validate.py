import pandas as pd

from etl.validate import validate

COLS = ["symbol", "trade_date", "open", "high", "low", "close", "volume"]


def _df(rows):
    return pd.DataFrame(rows, columns=COLS)


def test_rejects_bad_rows():
    df = _df([
        ["A", "2024-01-01", 10, 11, 9, 10, 100],
        ["A", "2024-01-02", -1, 11, 9, 10, 100],
        ["A", "2024-01-03", 10, 8, 9, 10, 100],
        ["A", "2024-01-04", None, 11, 9, 10, 100],
        ["A", "2024-01-05", 10, 11, 9, 10, -5],
    ])
    clean, rejected = validate(df, "trade_date")
    assert len(clean) == 1
    assert len(rejected) == 4


def test_duplicates_keep_last():
    df = _df([
        ["A", "2024-01-01", 10, 11, 9, 10, 100],
        ["A", "2024-01-01", 10, 11, 9, 12, 200],
    ])
    clean, rejected = validate(df, "trade_date")
    assert len(clean) == 1 and clean.iloc[0]["close"] == 12
    assert len(rejected) == 1


def test_outlier_flag():
    df = _df([
        ["A", "2024-01-01", 10, 11, 9, 10, 100],
        ["A", "2024-01-02", 10, 15, 9, 14, 100],
    ])
    clean, _ = validate(df, "trade_date", 0.20)
    assert clean["is_outlier"].tolist() == [False, True]
