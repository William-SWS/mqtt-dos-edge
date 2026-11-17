import numpy as np
import pandas as pd
import pytest

from mqtt_dos.pareto import (
    frontier_probability,
    hypervolume,
    mcc_replicates,
    pareto_mask,
    practical_ties,
)

AXES = {"maximize": ["mcc"], "minimize": ["p95", "memory"]}


def table(rows):  ## Uma configuração por linha: (nome, mcc, p95, memória).
    return pd.DataFrame(rows, columns=["name", "mcc", "p95", "memory"]).set_index("name")


def test_pareto_mask_simple_cases():
    df = table(
        [
            ("fast", 0.90, 1.0, 1.0),
            ("worse", 0.80, 2.0, 2.0),
            ("accurate", 0.95, 3.0, 1.0),
            ("copy", 0.90, 1.0, 1.0),
            ("light", 0.80, 2.0, 0.5),
        ]
    )
    assert pareto_mask(df, **AXES).tolist() == [True, False, True, True, True]


def test_eps_ties_table():
    df = table(
        [
            ("a", 0.900, 10.0, 1.0),
            ("b", 0.898, 10.4, 1.01),
            ("c", 0.880, 10.4, 1.01),
        ]
    )
    eps = {"mcc": (0.0, 0.005), "p95": (0.05, 0.005), "memory": (0.05, 1.0)}

    ties = practical_ties(df, eps=eps, **AXES)

    assert ties.loc["a", "tied_with"] == "b"
    assert ties.loc["c", "eps_dominated_by"] == "a, b"
    assert ties["eps_frontier"].tolist() == [True, True, False]


def test_frontier_probability_bounds():
    rng = np.random.default_rng(0)
    replicates = {
        "mcc": np.column_stack([np.full(500, 0.9), rng.normal(0.9, 0.05, 500), np.full(500, 0.5)]),
        "p95": np.column_stack([np.full(500, 1.0), np.full(500, 1.0), np.full(500, 2.0)]),
        "memory": np.ones((500, 3)),
    }

    probability = frontier_probability(replicates, **AXES)

    assert probability[2] == 0.0
    assert 0.0 < probability[1] < 1.0 and 0.0 < probability[0] < 1.0
    assert np.all((probability >= 0) & (probability <= 1))


def test_frontier_probability_resamples_whole_flows():
    is_dos = np.array([True] * 6 + [False] * 6)
    predicted = np.array([[True] * 5 + [False] * 6 + [True]])
    one_flow = np.zeros(12, int)

    replicates = mcc_replicates(is_dos, predicted, one_flow, n_boot=50)

    assert replicates.shape == (50, 1)
    assert np.allclose(replicates, replicates[0, 0])


def test_hypervolume_normalized_known_value():
    ideal, reference = {"mcc": 1.0, "p95": 0.0}, {"mcc": 0.0, "p95": 10.0}

    single = hypervolume(table([("a", 0.5, 5.0, 0)]), ideal=ideal, reference=reference)
    pair = hypervolume(
        table([("a", 0.75, 5.0, 0), ("b", 0.5, 2.5, 0)]), ideal=ideal, reference=reference
    )
    beyond = hypervolume(table([("a", -0.2, 12.0, 0)]), ideal=ideal, reference=reference)

    assert single == pytest.approx(0.25)
    assert pair == pytest.approx(0.5)
    assert beyond == 0.0
