"""Tests for chronological dataset partitioning."""

import pandas as pd
import pytest

from drawiq.splitting import chronological_split


@pytest.fixture
def dataset():
    """Create aligned synthetic features and targets."""
    index = pd.Index(range(20), name="draw_slot")

    X = pd.DataFrame(
        {"feature": range(20)},
        index=index,
    )

    y = pd.DataFrame(
        {"target_digit_1": [i % 10 for i in range(20)]},
        index=index,
    )

    return X, y


def test_default_partition_sizes(dataset):
    X, y = dataset
    split = chronological_split(X, y)

    assert len(split.train.X) == 14
    assert len(split.validation.X) == 3
    assert len(split.test.X) == 3


def test_custom_partition_sizes(dataset):
    X, y = dataset

    split = chronological_split(
        X,
        y,
        train_fraction=0.50,
        validation_fraction=0.25,
    )

    assert len(split.train.X) == 10
    assert len(split.validation.X) == 5
    assert len(split.test.X) == 5


def test_chronological_ordering(dataset):
    X, y = dataset
    split = chronological_split(X, y)

    assert split.train.X.index.max() < split.validation.X.index.min()
    assert split.validation.X.index.max() < split.test.X.index.min()


def test_dataset_preservation(dataset):
    X, y = dataset
    split = chronological_split(X, y)

    partitions = (
        split.train,
        split.validation,
        split.test,
    )

    combined_X = pd.concat([p.X for p in partitions])
    combined_y = pd.concat([p.y for p in partitions])

    pd.testing.assert_frame_equal(X, combined_X)
    pd.testing.assert_frame_equal(y, combined_y)


def test_feature_target_alignment(dataset):
    X, y = dataset
    split = chronological_split(X, y)

    for partition in (
        split.train,
        split.validation,
        split.test,
    ):
        assert partition.X.index.equals(partition.y.index)


def test_partitions_are_independent(dataset):
    X, y = dataset
    split = chronological_split(X, y)

    split.train.X.iloc[0, 0] = 999
    split.train.y.iloc[0, 0] = 9

    assert X.iloc[0, 0] == 0
    assert y.iloc[0, 0] == 0


def test_misaligned_indexes(dataset):
    X, y = dataset

    with pytest.raises(ValueError, match="not aligned"):
        chronological_split(X, y.iloc[::-1])


def test_duplicate_slots(dataset):
    X, y = dataset

    index = list(range(19)) + [18]

    X.index = index
    y.index = index

    with pytest.raises(ValueError, match="unique"):
        chronological_split(X, y)


def test_unsorted_slots(dataset):
    X, y = dataset

    with pytest.raises(ValueError, match="chronological"):
        chronological_split(X.iloc[::-1], y.iloc[::-1])


@pytest.mark.parametrize(
    "train_fraction, validation_fraction",
    [
        (0.0, 0.15),
        (-0.1, 0.15),
        (1.0, 0.15),
        (0.70, 0.0),
        (0.70, -0.1),
        (0.70, 1.0),
        (0.80, 0.20),
        (0.90, 0.20),
    ],
)
def test_invalid_fractions(
    dataset,
    train_fraction,
    validation_fraction,
):
    X, y = dataset

    with pytest.raises(ValueError):
        chronological_split(
            X,
            y,
            train_fraction=train_fraction,
            validation_fraction=validation_fraction,
        )


def test_empty_dataset(dataset):
    X, y = dataset

    with pytest.raises(ValueError, match="too small"):
        chronological_split(X.iloc[:0], y.iloc[:0])


def test_insufficient_observations(dataset):
    X, y = dataset

    with pytest.raises(ValueError, match="too small"):
        chronological_split(X.iloc[:2], y.iloc[:2])
