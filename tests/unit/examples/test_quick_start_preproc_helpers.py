import types

import pandas as pd
import pytest

pytest.importorskip("nvtabular")

from examples.quick_start.scripts.preproc.preprocessing import (  # noqa: E402
    PreprocessingRunner,
    filter_by_freq,
)


@pytest.fixture
def events():
    # user "a" has 1 event, "b" has 3 and "c" has 10
    return pd.DataFrame({"user": ["a"] + ["b"] * 3 + ["c"] * 10, "item": range(14)})


@pytest.mark.parametrize(
    "min_freq,max_freq,expected",
    [
        (2, None, {"b": 3, "c": 10}),
        (None, 5, {"a": 1, "b": 3}),
        (2, 5, {"b": 3}),
        (None, None, {"a": 1, "b": 3, "c": 10}),
    ],
)
def test_filter_by_freq_applies_both_bounds(events, min_freq, max_freq, expected):
    filtered = filter_by_freq(
        events, events, "user", min_freq=min_freq, max_freq=max_freq
    )
    assert filtered["user"].value_counts().to_dict() == expected
    assert list(filtered.columns) == ["user", "item"]


@pytest.mark.parametrize("num_rows", [10, 19, 20, 100])
def test_random_split_keeps_train_rows_when_eval_rounds_to_zero(num_rows):
    runner = types.SimpleNamespace(
        gpu=False,
        args=types.SimpleNamespace(
            dataset_split_strategy="random", random_split_eval_perc=0.05
        ),
    )
    df = pd.DataFrame({"x": range(num_rows)})
    train_df, eval_df = PreprocessingRunner.split_datasets(runner, df)
    num_eval = int(num_rows * 0.05)
    assert len(eval_df) == num_eval
    assert len(train_df) == num_rows - num_eval
    assert sorted(pd.concat([train_df, eval_df])["x"]) == list(range(num_rows))
