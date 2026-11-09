import json

import numpy as np
import pandas as pd
import pytest

from mqtt_dos import RunConfig
from mqtt_dos.choice import (
    choice_sensitivity,
    choose_models,
    choose_selector,
    confirm_on_test,
    write_choice,
)

Y = np.array((["DoS"] * 5 + ["normal"] * 5) * 40)
GROUPS = np.repeat([f"flow{index}" for index in range(40)], 10)
PERFECT = Y.copy()
NOISY = np.where(np.arange(len(Y)) % 3 == 0, np.where(Y == "DoS", "normal", "DoS"), Y)


def cost(  ## Uma linha da tabela de custos.
    n_features=10, demanding=3, uses_label=False, nogueira=1.0
):
    return {
        "n_features": n_features,
        "n_mqtt_dissector": demanding,
        "n_stateful": 0,
        "uses_label": uses_label,
        "nogueira": nogueira,
    }


def scenario(  ## Uma família com os seletores dados: (custos, predições). Os perfeitos são equivalentes entre si.
    candidates: dict[str, tuple[dict, np.ndarray]], model="DecisionTree"
):
    rows, predictions = [], {}
    for selector, (_, predicted) in candidates.items():
        rows.append(
            {"selector": selector, "model": model, "mcc": 0.99 if predicted is PERFECT else 0.4}
        )
        predictions[(selector, model)] = predicted
    costs = pd.DataFrame({selector: spec for selector, (spec, _) in candidates.items()}).T
    return pd.DataFrame(rows), predictions, costs


def run(candidates, **kwargs):
    results, predictions, costs = scenario(candidates, **kwargs)
    return choose_selector(results, Y, predictions, GROUPS, costs, n_boot=200)


def chosen_row(table):
    return table[table["chosen"]].iloc[0]


def test_rule_prefers_label_free_among_equivalents():
    table = run(
        {
            "supervised": (cost(n_features=5, uses_label=True), PERFECT),
            "label_free": (cost(n_features=11), PERFECT),
        }
    )

    assert chosen_row(table)["selector"] == "label_free"
    assert chosen_row(table)["reason"] == "não usa o rótulo"


@pytest.mark.parametrize(
    ("winner", "loser", "reason"),
    [
        (cost(n_features=11), cost(n_features=5, uses_label=True), "não usa o rótulo"),
        (
            cost(n_features=8, demanding=5),
            cost(n_features=11, demanding=0),
            "menos features distintas",
        ),
        (
            cost(n_features=8, demanding=2, nogueira=0.5),
            cost(n_features=8, demanding=4, nogueira=1.0),
            "menos features com dissector ou estado",
        ),
        (cost(nogueira=1.0), cost(nogueira=0.9), "maior estabilidade"),
    ],
)
def test_rule_is_lexicographic(winner, loser, reason):
    table = run({"loser": (loser, PERFECT), "winner": (winner, PERFECT)})

    assert chosen_row(table)["selector"] == "winner"
    assert chosen_row(table)["reason"] == reason
    assert table.set_index("selector").loc["loser", "reason"] == f"perde em: {reason}"


def test_a_cheaper_selector_outside_the_equivalence_is_not_considered():
    table = run(
        {
            "cheap_but_worse": (cost(n_features=3), NOISY),
            "costly_and_best": (cost(n_features=11, uses_label=True), PERFECT),
        }
    )

    assert chosen_row(table)["selector"] == "costly_and_best"
    assert chosen_row(table)["reason"] == "única equivalente ao melhor"
    assert table.set_index("selector").loc["cheap_but_worse", "reason"] == "fora da equivalência"


def test_a_selector_without_costs_is_refused():
    results, predictions, costs = scenario({"a": (cost(), PERFECT), "b": (cost(), PERFECT)})

    with pytest.raises(ValueError, match="faltam custos.*'b'"):
        choose_selector(results, Y, predictions, GROUPS, costs.drop(index="b"), n_boot=200)


def test_every_family_gets_exactly_one_choice():
    first, predictions_a, costs = scenario(
        {"a": (cost(), PERFECT), "b": (cost(n_features=4), PERFECT)}, model="RF"
    )
    second, predictions_b, _ = scenario({"a": (cost(), NOISY), "b": (cost(), NOISY)}, model="LDA")
    results = pd.concat([first, second], ignore_index=True)
    predictions = predictions_a | predictions_b

    table = choose_selector(results, Y, predictions, GROUPS, costs, n_boot=200)

    assert table.groupby("model")["chosen"].sum().to_dict() == {"LDA": 1, "RF": 1}
    assert len(table) == 4


def test_configurations_without_predictions_are_ignored():
    results, predictions, costs = scenario({"a": (cost(), PERFECT), "b": (cost(), PERFECT)})
    failed = pd.DataFrame([{"selector": "b", "model": "SVM", "mcc": np.nan}])

    table = choose_selector(
        pd.concat([results, failed], ignore_index=True), Y, predictions, GROUPS, costs, n_boot=200
    )

    assert "SVM" not in set(table["model"])


def test_choose_models_marks_the_families_equivalent_to_the_best():
    first, predictions_a, costs = scenario({"a": (cost(), PERFECT)}, model="RF")
    second, predictions_b, _ = scenario({"a": (cost(), PERFECT)}, model="DT")
    third, predictions_c, _ = scenario({"a": (cost(), NOISY)}, model="LDA")
    results = pd.concat([first, second, third], ignore_index=True)
    predictions = predictions_a | predictions_b | predictions_c
    selector_choice = choose_selector(results, Y, predictions, GROUPS, costs, n_boot=200)

    families = choose_models(Y, predictions, GROUPS, selector_choice, n_boot=200)

    assert dict(zip(families["model"], families["equivalent"], strict=True)) == {
        "DT": True,
        "RF": True,
        "LDA": False,
    }


def make_study(n_flows=60, size=10):  ## Uma coluna forte, uma de ruído e fluxos de tamanho igual.
    rng = np.random.default_rng(0)
    n = n_flows * size
    is_dos = rng.random(n) < 0.5
    X = pd.DataFrame(
        {"strong": np.where(is_dos, 2.0, 0.0) + rng.normal(size=n), "noise": rng.normal(size=n)}
    )
    y = pd.Series(np.where(is_dos, "DoS", "normal"))
    groups = pd.Series(np.repeat([f"flow{index}" for index in range(n_flows)], size))
    is_mqtt = pd.Series(is_dos | (rng.random(n) < 0.3))
    return X, y, groups, is_mqtt


def test_choice_sensitivity_reports_every_seed():
    X, y, groups, is_mqtt = make_study()
    config = RunConfig(models=("DecisionTree", "LDA"))
    finalists = {"DecisionTree": ("ANOVA", {"max_depth": 3}), "LDA": ("ANOVA", {})}

    table = choice_sensitivity(X, y, groups, is_mqtt, finalists, config, seeds=(1, 2, 3))

    assert sorted(set(table["seed"])) == [1, 2, 3]
    assert len(table) == 3 * len(finalists)
    assert table.groupby("seed")["wins"].sum().tolist() == [1, 1, 1]


def test_confirm_on_test_reports_a_divergence_without_redoing_the_choice():
    predictions = {
        ("A", "RF"): PERFECT,
        ("B", "RF"): PERFECT,
        ("C", "RF"): NOISY,
    }
    in_validation = {("A", "RF"): True, ("B", "RF"): True, ("C", "RF"): True}

    table = confirm_on_test(Y, predictions, GROUPS, ("A", "RF"), in_validation, n_boot=200)

    verdicts = table.set_index("selector")
    assert verdicts.loc["B", "test_equivalent"]
    assert not verdicts.loc["C", "test_equivalent"]
    assert verdicts["diverges"].to_dict() == {"B": False, "C": True}
    assert set(table.columns) >= {"mcnemar_p", "holm_p", "holm_rejects", "p_worse", "p_rope"}
    assert ("A", "RF") not in set(zip(table["selector"], table["model"], strict=True))


def test_write_choice_creates_one_file_per_table(tmp_path):
    table = pd.DataFrame({"a": [1, 2]})

    write_choice(tmp_path / "choice", {"selector_choice": table}, {"model": 0.9})

    assert pd.read_csv(tmp_path / "choice" / "selector_choice.csv").equals(table)
    assert json.loads((tmp_path / "choice" / "variance_decomposition.json").read_text()) == {
        "model": 0.9
    }
