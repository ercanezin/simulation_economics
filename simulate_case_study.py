#!/usr/bin/env python3
"""Synthetic macroeconomic case study for the UYIK manuscript.

The script intentionally uses only the Python standard library so the reported
table can be regenerated in a clean environment without installing packages.
It simulates a panel-like macroeconomic forecasting task, fits an OLS baseline
and a small random-forest regressor, and prints the evaluation table used in
the manuscript.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Iterable


SEED = 20260428
FEATURES = [
    "inflation",
    "unemployment",
    "investment",
    "interest_rate",
    "credit_growth",
    "structural_break",
]


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values)


def simulate_panel() -> list[dict[str, float]]:
    rng = random.Random(SEED)
    rows: list[dict[str, float]] = []
    years = range(2016, 2025)

    for country_id in range(1, 46):
        productivity = rng.gauss(0.0, 0.75)
        base_inflation = rng.uniform(2.0, 12.0)
        base_unemployment = rng.uniform(4.0, 14.0)
        base_investment = rng.uniform(17.0, 30.0)
        base_rate = base_inflation + rng.uniform(1.0, 5.5)
        base_credit = rng.uniform(-2.0, 10.0)

        for year in years:
            covid_shock = 1.0 if year == 2020 else 0.0
            inflation_shock = 1.0 if year in (2022, 2023) else 0.0
            local_reconstruction = 1.0 if year == 2023 and country_id % 5 == 0 else 0.0
            structural_break = (
                1.0 if covid_shock or inflation_shock or local_reconstruction else 0.0
            )

            inflation = max(
                0.4,
                rng.gauss(
                    base_inflation
                    + 1.2 * covid_shock
                    + rng.uniform(3.0, 10.0) * inflation_shock,
                    2.1,
                ),
            )
            interest_rate = max(
                0.2,
                rng.gauss(base_rate + 0.28 * inflation + 3.8 * inflation_shock, 2.4),
            )
            unemployment = max(
                2.0,
                rng.gauss(
                    base_unemployment + 2.4 * covid_shock - 0.08 * base_investment, 1.35
                ),
            )
            investment = max(
                8.0,
                rng.gauss(
                    base_investment
                    - 3.5 * covid_shock
                    + 2.8 * local_reconstruction
                    + 1.1 * productivity,
                    2.3,
                ),
            )
            credit_growth = rng.gauss(
                base_credit - 0.11 * interest_rate + 2.0 * inflation_shock, 3.1
            )

            nonlinear_penalty = -0.055 * max(inflation - 8.0, 0.0) ** 2
            credit_investment_effect = (
                1.85 if credit_growth > 4.0 and investment > 23.0 else 0.0
            )
            credit_contraction = -0.85 if credit_growth < -2.0 else 0.0
            rate_inflation_stress = (
                -1.30 if interest_rate > 14.0 and inflation > 12.0 else 0.0
            )
            break_effect = (
                -1.75 * covid_shock
                - 0.95 * inflation_shock
                - 0.35 * local_reconstruction
            )
            noise = rng.gauss(0.0, 1.0)

            gdp_growth = (
                2.20
                + productivity
                + 0.105 * investment
                - 0.185 * unemployment
                - 0.050 * inflation
                - 0.018 * interest_rate
                + 0.018 * credit_growth
                + credit_investment_effect
                + credit_contraction
                + rate_inflation_stress
                + nonlinear_penalty
                + break_effect
                + noise
            )

            rows.append(
                {
                    "country_id": float(country_id),
                    "year": float(year),
                    "inflation": inflation,
                    "unemployment": unemployment,
                    "investment": investment,
                    "interest_rate": interest_rate,
                    "credit_growth": credit_growth,
                    "structural_break": structural_break,
                    "gdp_growth": gdp_growth,
                }
            )

    return rows


def as_matrix(rows: list[dict[str, float]]) -> tuple[list[list[float]], list[float]]:
    x = [[row[name] for name in FEATURES] for row in rows]
    y = [row["gdp_growth"] for row in rows]
    return x, y


def train_test_split(
    rows: list[dict[str, float]],
) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    rng = random.Random(SEED + 1)
    shuffled = rows[:]
    rng.shuffle(shuffled)
    split_at = int(len(shuffled) * 0.70)
    return shuffled[:split_at], shuffled[split_at:]


def solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    aug = [row[:] + [b[i]] for i, row in enumerate(a)]

    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            raise ValueError("Singular matrix in OLS fit")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        pivot_value = aug[col][col]
        aug[col] = [value / pivot_value for value in aug[col]]

        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            if factor:
                aug[row] = [aug[row][i] - factor * aug[col][i] for i in range(n + 1)]

    return [aug[i][-1] for i in range(n)]


def fit_ols(x: list[list[float]], y: list[float]) -> list[float]:
    design = [[1.0] + row for row in x]
    width = len(design[0])
    xtx = [[0.0 for _ in range(width)] for _ in range(width)]
    xty = [0.0 for _ in range(width)]

    for row, target in zip(design, y):
        for i in range(width):
            xty[i] += row[i] * target
            for j in range(width):
                xtx[i][j] += row[i] * row[j]

    for i in range(1, width):
        xtx[i][i] += 1e-8

    return solve_linear_system(xtx, xty)


def predict_ols(beta: list[float], x: list[list[float]]) -> list[float]:
    return [
        beta[0] + sum(beta[i + 1] * value for i, value in enumerate(row)) for row in x
    ]


@dataclass
class Node:
    value: float
    feature: int | None = None
    threshold: float | None = None
    left: "Node | None" = None
    right: "Node | None" = None


def squared_error(indices: list[int], y: list[float]) -> float:
    if not indices:
        return 0.0
    total = sum(y[i] for i in indices)
    total_sq = sum(y[i] * y[i] for i in indices)
    return total_sq - (total * total / len(indices))


def candidate_thresholds(values: list[float]) -> list[float]:
    unique = sorted(set(values))
    if len(unique) <= 1:
        return []
    if len(unique) <= 12:
        return [(unique[i] + unique[i + 1]) / 2.0 for i in range(len(unique) - 1)]
    quantiles = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
    return [
        unique[min(len(unique) - 2, max(0, int(q * (len(unique) - 1))))]
        for q in quantiles
    ]


def build_tree(
    x: list[list[float]],
    y: list[float],
    indices: list[int],
    rng: random.Random,
    depth: int = 0,
    max_depth: int = 6,
    min_leaf: int = 6,
) -> Node:
    current_value = mean(y[i] for i in indices)
    if depth >= max_depth or len(indices) < min_leaf * 2:
        return Node(value=current_value)

    feature_count = len(x[0])
    mtry = max(2, int(math.sqrt(feature_count)) + 1)
    sampled_features = rng.sample(range(feature_count), mtry)
    best_feature = None
    best_threshold = None
    best_left: list[int] = []
    best_right: list[int] = []
    best_score = squared_error(indices, y)

    for feature in sampled_features:
        thresholds = candidate_thresholds([x[i][feature] for i in indices])
        for threshold in thresholds:
            left = [i for i in indices if x[i][feature] <= threshold]
            right = [i for i in indices if x[i][feature] > threshold]
            if len(left) < min_leaf or len(right) < min_leaf:
                continue
            score = squared_error(left, y) + squared_error(right, y)
            if score < best_score:
                best_feature = feature
                best_threshold = threshold
                best_left = left
                best_right = right
                best_score = score

    if best_feature is None or best_threshold is None:
        return Node(value=current_value)

    return Node(
        value=current_value,
        feature=best_feature,
        threshold=best_threshold,
        left=build_tree(x, y, best_left, rng, depth + 1, max_depth, min_leaf),
        right=build_tree(x, y, best_right, rng, depth + 1, max_depth, min_leaf),
    )


def predict_tree(node: Node, row: list[float]) -> float:
    current = node
    while current.feature is not None and current.threshold is not None:
        if row[current.feature] <= current.threshold:
            current = current.left if current.left is not None else current
        else:
            current = current.right if current.right is not None else current
    return current.value


def fit_random_forest(
    x: list[list[float]],
    y: list[float],
    n_trees: int = 120,
) -> list[Node]:
    rng = random.Random(SEED + 2)
    n = len(x)
    trees = []
    for _ in range(n_trees):
        sample = [rng.randrange(n) for _ in range(n)]
        trees.append(build_tree(x, y, sample, rng))
    return trees


def predict_random_forest(trees: list[Node], x: list[list[float]]) -> list[float]:
    return [mean(predict_tree(tree, row) for tree in trees) for row in x]


def metrics(y_true: list[float], y_pred: list[float]) -> dict[str, float]:
    errors = [actual - predicted for actual, predicted in zip(y_true, y_pred)]
    rmse = math.sqrt(mean(error * error for error in errors))
    mae = mean(abs(error) for error in errors)
    y_bar = mean(y_true)
    sst = sum((actual - y_bar) ** 2 for actual in y_true)
    sse = sum(error * error for error in errors)
    return {"RMSE": rmse, "MAE": mae, "R2": 1.0 - sse / sst}


def permutation_importance(
    trees: list[Node],
    x_test: list[list[float]],
    y_test: list[float],
) -> list[tuple[str, float]]:
    rng = random.Random(SEED + 3)
    baseline_rmse = metrics(y_test, predict_random_forest(trees, x_test))["RMSE"]
    results: list[tuple[str, float]] = []

    for feature_idx, feature_name in enumerate(FEATURES):
        permuted = [row[:] for row in x_test]
        values = [row[feature_idx] for row in permuted]
        rng.shuffle(values)
        for row, value in zip(permuted, values):
            row[feature_idx] = value
        permuted_rmse = metrics(y_test, predict_random_forest(trees, permuted))["RMSE"]
        results.append((feature_name, permuted_rmse - baseline_rmse))

    return sorted(results, key=lambda item: item[1], reverse=True)


def plot_importance(importance: list[tuple[str, float]]) -> None:
    try:
        import matplotlib.pyplot as plt

        features = [item[0].replace("_", " ").title() for item in importance][::-1]
        scores = [item[1] for item in importance][::-1]

        plt.figure(figsize=(8, 4))
        plt.barh(features, scores, color="#4C72B0")
        plt.xlabel("Permutation RMSE Increase")
        plt.title("Random Forest Feature Importance")
        plt.tight_layout()
        plt.savefig("figure1_feature_importance.png", dpi=300)
    except ImportError:
        pass


def main() -> None:
    rows = simulate_panel()
    train_rows, test_rows = train_test_split(rows)
    x_train, y_train = as_matrix(train_rows)
    x_test, y_test = as_matrix(test_rows)

    beta = fit_ols(x_train, y_train)
    ols_pred = predict_ols(beta, x_test)
    ols_metrics = metrics(y_test, ols_pred)

    forest = fit_random_forest(x_train, y_train)
    forest_pred = predict_random_forest(forest, x_test)
    forest_metrics = metrics(y_test, forest_pred)
    importance = permutation_importance(forest, x_test, y_test)
    plot_importance(importance)

    print(f"Synthetic macroeconomic case study, seed={SEED}")
    print(
        f"Observations: {len(rows)} total, {len(train_rows)} train, {len(test_rows)} test"
    )
    print()
    print("| Model | RMSE | MAE | R-squared |")
    print("|---|---:|---:|---:|")
    print(
        f"| OLS baseline | {ols_metrics['RMSE']:.3f} | {ols_metrics['MAE']:.3f} | {ols_metrics['R2']:.3f} |"
    )
    print(
        f"| Random Forest | {forest_metrics['RMSE']:.3f} | {forest_metrics['MAE']:.3f} | {forest_metrics['R2']:.3f} |"
    )
    print()
    print("| Feature | RF permutation RMSE increase |")
    print("|---|---:|")
    for name, increase in importance[:5]:
        print(f"| {name} | {increase:.3f} |")


if __name__ == "__main__":
    main()
