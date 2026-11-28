import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.fuel_sales.data import build_preprocessor
from src.fuel_sales.evaluate import evaluate_by_subgroup


def _create_synthetic_model_and_data():
    """Helper to create a small deterministic model and synthetic test data."""
    num_cols = ["highway_distance_km", "nearby_pumps", "price_rs", "trucks_passing", "temp_c", "staff"]
    cat_cols = ["ownership", "zone"]
    feature_cols = num_cols + cat_cols

    preprocessor = build_preprocessor(num_cols, cat_cols)
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", Ridge(alpha=1.0))
    ])

    # Small training set
    train_df = pd.DataFrame({
        "highway_distance_km": [5.0, 10.0, 2.0, 7.0],
        "nearby_pumps": [4, 6, 8, 3],
        "price_rs": [95.0, 96.0, 94.0, 95.5],
        "trucks_passing": [500, 600, 800, 400],
        "temp_c": [30.0, 32.0, 28.0, 29.0],
        "staff": [10, 12, 8, 9],
        "ownership": ["private", "public_sector", "cooperative", "private"],
        "zone": ["Highway", "City", "Industrial", "City"],
        "litres_per_day": [18000.0, 20000.0, 15000.0, 19000.0]
    })
    pipeline.fit(train_df[feature_cols], train_df["litres_per_day"])

    # Evaluation set where Industrial zone intentionally has higher discrepancies
    eval_df = pd.DataFrame({
        "highway_distance_km": [5.0, 10.0, 2.0, 2.5],
        "nearby_pumps": [4, 6, 8, 9],
        "price_rs": [95.0, 96.0, 94.0, 93.5],
        "trucks_passing": [500, 600, 800, 850],
        "temp_c": [30.0, 32.0, 28.0, 27.5],
        "staff": [10, 12, 8, 7],
        "ownership": ["private", "public_sector", "cooperative", "cooperative"],
        "zone": ["Highway", "City", "Industrial", "Industrial"],
        # Industrial targets are offset to create highest MAE
        "litres_per_day": [18050.0, 20100.0, 25000.0, 27000.0]
    })

    return pipeline, eval_df, feature_cols


def test_evaluate_by_subgroup_worst_group_detection():
    """Verify that evaluate_by_subgroup correctly computes MAE per zone and identifies worst group."""
    model, eval_df, feature_cols = _create_synthetic_model_and_data()

    group_maes, worst_group = evaluate_by_subgroup(
        model=model,
        df=eval_df,
        group_col="zone",
        target_col="litres_per_day",
        feature_cols=feature_cols
    )

    # Check that all zones in eval_df are present
    assert "Highway" in group_maes
    assert "City" in group_maes
    assert "Industrial" in group_maes

    # Industrial was constructed to have the largest error
    assert worst_group == "Industrial"
    assert group_maes["Industrial"] > group_maes["Highway"]
    assert group_maes["Industrial"] > group_maes["City"]


def test_evaluate_by_subgroup_single_zone():
    """Verify correct calculation when only one zone group is provided."""
    model, eval_df, feature_cols = _create_synthetic_model_and_data()
    single_zone_df = eval_df[eval_df["zone"] == "City"].copy()

    group_maes, worst_group = evaluate_by_subgroup(
        model=model,
        df=single_zone_df,
        group_col="zone",
        target_col="litres_per_day",
        feature_cols=feature_cols
    )

    assert len(group_maes) == 1
    assert "City" in group_maes
    assert worst_group == "City"
    assert group_maes["City"] >= 0.0
