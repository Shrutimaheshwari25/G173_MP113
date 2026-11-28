import pandas as pd
import numpy as np
from src.fuel_sales.retrain import (
    load_and_split_later_data,
    build_v2_training_data,
    evaluate_promotion_rule,
    train_v2_model
)


def test_load_and_split_later_data_temporal_order():
    """Verify that later data is chronologically sorted and split cleanly 70/30."""
    # Create synthetic out-of-order date records
    dates = [
        "2026-08-01", "2026-07-05", "2026-07-20", "2026-08-15",
        "2026-07-01", "2026-08-20", "2026-07-10", "2026-08-10",
        "2026-07-15", "2026-08-25"
    ]
    df = pd.DataFrame({
        "date": dates,
        "value": range(10)
    })

    split_70, split_30 = load_and_split_later_data(df, split_ratio=0.7)

    # 10 records: 7 in 70% split, 3 in 30% split
    assert len(split_70) == 7
    assert len(split_30) == 3

    # Check temporal ordering (no future leakage into training split)
    max_train_date = pd.to_datetime(split_70["date"]).max()
    min_test_date = pd.to_datetime(split_30["date"]).min()
    assert max_train_date <= min_test_date


def test_build_v2_training_data_combination():
    """Verify clean concatenation of historical train and later 70% data."""
    train_df = pd.DataFrame({"record_id": ["T1", "T2"], "litres_per_day": [1000, 2000]})
    later_70_df = pd.DataFrame({"record_id": ["L1"], "litres_per_day": [1500]})

    combined = build_v2_training_data(train_df, later_70_df)

    assert len(combined) == 3
    assert list(combined["record_id"]) == ["T1", "T2", "L1"]


def test_evaluate_promotion_rule_success_and_failure():
    """Verify client's mandatory 8% improvement threshold rule."""
    # Case 1: 15.9% improvement (e.g., actual experiment results) -> PROMOTED
    is_promoted, imp_pct, decision = evaluate_promotion_rule(
        mae_v1=1924.56,
        mae_v2=1618.63,
        threshold=0.08
    )
    assert is_promoted is True
    assert imp_pct >= 8.0
    assert decision == "promoted"

    # Case 2: Only 5% improvement (< 8%) -> RETAINED_V1
    is_promoted, imp_pct, decision = evaluate_promotion_rule(
        mae_v1=1000.0,
        mae_v2=950.0,
        threshold=0.08
    )
    assert is_promoted is False
    assert imp_pct == 5.0
    assert decision == "retained_v1"

    # Case 3: v2 performs worse -> RETAINED_V1
    is_promoted, imp_pct, decision = evaluate_promotion_rule(
        mae_v1=1000.0,
        mae_v2=1100.0,
        threshold=0.08
    )
    assert is_promoted is False
    assert decision == "retained_v1"


def test_train_v2_model_pipeline_execution():
    """Verify that train_v2_model fits and predicts valid fuel sales."""
    num_cols = ["highway_distance_km", "nearby_pumps", "price_rs", "trucks_passing", "temp_c", "staff"]
    cat_cols = ["ownership", "zone"]

    sample_train = pd.DataFrame({
        "highway_distance_km": [5.0, 10.0, 3.0, 7.0],
        "nearby_pumps": [4, 8, 5, 6],
        "price_rs": [95.0, 96.0, 94.0, 95.5],
        "trucks_passing": [500, 600, 700, 550],
        "temp_c": [30.0, 32.0, 28.0, 31.0],
        "staff": [10, 12, 8, 11],
        "ownership": ["public_sector", "private", "cooperative", "public_sector"],
        "zone": ["Highway", "City", "Industrial", "City"],
        "litres_per_day": [18000, 22000, 15000, 20000]
    })

    pipeline = train_v2_model(sample_train, num_cols, cat_cols)
    assert hasattr(pipeline, "predict")

    test_sample = sample_train.iloc[:1].copy()
    preds = pipeline.predict(test_sample[num_cols + cat_cols])
    assert len(preds) == 1
    assert preds[0] > 0
