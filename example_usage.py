"""
Comprehensive Examples for DES Lithium Extraction Prediction System.

This module demonstrates all major functionalities of the system through
seven detailed examples:
1. Database initialization and sample data
2. Model training on experimental data
3. Prediction for new DES formulations
4. Single-objective optimization (maximize extraction)
5. Multi-objective optimization (extraction vs selectivity)
6. Feature importance analysis
7. Batch screening of DES candidates

Run individual examples or all at once:
    python example_usage.py          # Run all examples
    python example_usage.py --example 1  # Run specific example
"""

import os
import sys
import logging
import numpy as np

# Add project directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import COMMON_HBDS, COMMON_HBAS, MODEL_DIR, MODEL_PATH
from database import DESDatabase
from descriptors import DescriptorCalculator
from model import DESExtractionModel
from optimizer import DESOptimizer
from app import DESLithiumExtractionApp

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def example_1_initialize_database():
    """
    Example 1: Initialize database and add sample DES recipes.
    
    Demonstrates:
    - Creating the SQLite database
    - Inserting realistic DES recipes
    - Querying and exploring the data
    """
    print("\n" + "=" * 60)
    print("Example 1: Initialize Database and Add Sample Data")
    print("=" * 60)
    
    # Initialize database
    db = DESDatabase()
    
    # Insert sample data (if not already present)
    df = db.export_to_dataframe()
    if df.empty:
        count = db.insert_sample_data()
        print(f"Inserted {count} sample data points")
    else:
        print(f"Database already contains {len(df)} data points")
    
    # Explore the data
    df = db.export_to_dataframe()
    print(f"\nDataset overview:")
    print(f"  Total experiments: {len(df)}")
    print(f"  Unique DES recipes: {df['des_id'].nunique()}")
    print(f"  HBD types: {df['hbd_name'].unique()}")
    print(f"  HBA types: {df['hba_name'].unique()}")
    print(f"  Battery types: {df['battery_type'].unique()}")
    
    print(f"\nLi extraction rate statistics:")
    print(f"  Mean: {df['li_extraction_rate'].mean():.1f}%")
    print(f"  Std:  {df['li_extraction_rate'].std():.1f}%")
    print(f"  Min:  {df['li_extraction_rate'].min():.1f}%")
    print(f"  Max:  {df['li_extraction_rate'].max():.1f}%")
    
    # Query by HBD
    print("\nCitric acid experiments:")
    citric_df = db.query_by_hbd("citric_acid")
    print(f"  Count: {len(citric_df)}")
    print(f"  Avg Li extraction: {citric_df['li_extraction_rate'].mean():.1f}%")
    
    # Query by extraction rate
    print("\nHigh extraction experiments (>90%):")
    high_df = db.query_by_extraction_rate(90, 100)
    print(f"  Count: {len(high_df)}")
    for _, row in high_df.iterrows():
        print(f"  {row['hbd_name']} + {row['hba_name']}: {row['li_extraction_rate']:.1f}%")
    
    db.close()
    print("\nExample 1 complete!")


def example_2_train_model():
    """
    Example 2: Train prediction model on sample data.
    
    Demonstrates:
    - Loading data from database
    - Feature preparation
    - Training with cross-validation
    - Model evaluation
    - Saving the trained model
    """
    print("\n" + "=" * 60)
    print("Example 2: Train Prediction Model")
    print("=" * 60)
    
    # Initialize database and get data
    db = DESDatabase()
    df = db.export_to_dataframe()
    
    if df.empty:
        db.insert_sample_data()
        df = db.export_to_dataframe()
    
    print(f"Training on {len(df)} experiments")
    
    # Initialize model
    model = DESExtractionModel(model_type="xgboost")
    
    # Prepare features
    X = model.prepare_features(df)
    y = df["li_extraction_rate"].values
    
    print(f"Feature matrix shape: {X.shape}")
    print(f"Target range: {y.min():.1f} - {y.max():.1f}%")
    
    # Train with cross-validation
    print("\nTraining with 5-fold cross-validation...")
    cv_metrics = model.train_with_cv(X, y, n_folds=5)
    
    print(f"\nCross-validation results:")
    print(f"  R²:  {cv_metrics['cv_r2_mean']:.4f} ± {cv_metrics['cv_r2_std']:.4f}")
    print(f"  RMSE: {cv_metrics['cv_rmse_mean']:.4f} ± {cv_metrics['cv_rmse_std']:.4f}")
    print(f"  MAE: {cv_metrics['cv_mae_mean']:.4f} ± {cv_metrics['cv_mae_std']:.4f}")
    
    # Train/test split evaluation
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model.model.fit(model.scaler.transform(X_train), y_train)
    test_metrics = model.evaluate(X_test, y_test)
    
    print(f"\nTest set evaluation:")
    print(f"  R²:  {test_metrics['r2']:.4f}")
    print(f"  RMSE: {test_metrics['rmse']:.4f}")
    print(f"  MAE: {test_metrics['mae']:.4f}")
    
    # Save model
    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save_model(MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}")
    
    db.close()
    print("\nExample 2 complete!")
    
    return model


def example_3_predict_extraction():
    """
    Example 3: Predict Li extraction rate for new DES formulations.
    
    Demonstrates:
    - Loading a trained model
    - Predicting extraction for various DES combinations
    - Comparing predictions across different conditions
    """
    print("\n" + "=" * 60)
    print("Example 3: Predict Li Extraction Rate")
    print("=" * 60)
    
    # Load trained model
    model = DESExtractionModel()
    model.load_model(MODEL_PATH)
    
    # Test DES combinations
    test_cases = [
        {
            "name": "Citric Acid + ChCl (standard)",
            "hbd_smiles": COMMON_HBDS["citric_acid"]["smiles"],
            "hba_smiles": COMMON_HBAS["choline_chloride"]["smiles"],
            "molar_ratio": 1.0,
            "temperature": 80.0,
            "time_hours": 4.0,
            "sl_ratio": 0.02,
        },
        {
            "name": "Malic Acid + ChCl (high temp)",
            "hbd_smiles": COMMON_HBDS["malic_acid"]["smiles"],
            "hba_smiles": COMMON_HBAS["choline_chloride"]["smiles"],
            "molar_ratio": 1.0,
            "temperature": 90.0,
            "time_hours": 6.0,
            "sl_ratio": 0.02,
        },
        {
            "name": "Oxalic Acid + Betaine (selective)",
            "hbd_smiles": COMMON_HBDS["oxalic_acid"]["smiles"],
            "hba_smiles": COMMON_HBAS["betaine"]["smiles"],
            "molar_ratio": 1.0,
            "temperature": 60.0,
            "time_hours": 4.0,
            "sl_ratio": 0.02,
        },
        {
            "name": "Lactic Acid + ChCl (low S/L)",
            "hbd_smiles": COMMON_HBDS["lactic_acid"]["smiles"],
            "hba_smiles": COMMON_HBAS["choline_chloride"]["smiles"],
            "molar_ratio": 2.0,
            "temperature": 80.0,
            "time_hours": 4.0,
            "sl_ratio": 0.01,
        },
    ]
    
    print("\nPredictions for new DES formulations:")
    print("-" * 60)
    
    for case in test_cases:
        des_features = {
            "hbd_smiles": case["hbd_smiles"],
            "hba_smiles": case["hba_smiles"],
            "molar_ratio": case["molar_ratio"],
            "water_content": 5.0,
        }
        
        exp_conditions = {
            "temperature": case["temperature"],
            "time_hours": case["time_hours"],
            "solid_liquid_ratio": case["sl_ratio"],
            "stirring_speed": 200.0,
            "particle_size": 100.0,
        }
        
        li_rate = model.predict(des_features, exp_conditions)
        selectivity = model.predict_selectivity(des_features, exp_conditions)
        
        print(f"\n{case['name']}:")
        print(f"  Li extraction: {li_rate:.1f}%")
        print(f"  Co extraction: {selectivity['co_extraction_rate']:.1f}%")
        print(f"  Ni extraction: {selectivity['ni_extraction_rate']:.1f}%")
        print(f"  Li/Co selectivity: {selectivity['li_selectivity_over_co']:.2f}")
        print(f"  Li/Ni selectivity: {selectivity['li_selectivity_over_ni']:.2f}")
    
    print("\nExample 3 complete!")


def example_4_optimize_extraction():
    """
    Example 4: Optimize DES recipe for maximum extraction.
    
    Demonstrates:
    - Bayesian optimization with Optuna
    - Finding optimal DES composition
    - Finding optimal experimental conditions
    """
    print("\n" + "=" * 60)
    print("Example 4: Optimize DES for Maximum Extraction")
    print("=" * 60)
    
    # Setup
    db = DESDatabase()
    df = db.export_to_dataframe()
    if df.empty:
        db.insert_sample_data()
        df = db.export_to_dataframe()
    
    model = DESExtractionModel()
    X = model.prepare_features(df)
    y = df["li_extraction_rate"].values
    model.train_with_cv(X, y)
    
    optimizer = DESOptimizer(model, db)
    
    # Optimize for extraction rate
    print("\nRunning optimization (50 trials)...")
    result = optimizer.optimize_extraction_rate(
        target_rate=95.0,
        constraints={
            "max_viscosity": 500,
            "min_selectivity": 3.0,
            "temperature_range": (40, 90),
            "time_range": (1, 12),
        },
        n_trials=50,
    )
    
    print("\nOptimal conditions found:")
    for key, value in result.items():
        print(f"  {key}: {value}")
    
    db.close()
    print("\nExample 4 complete!")


def example_5_multi_objective_optimization():
    """
    Example 5: Multi-objective optimization (extraction vs selectivity).
    
    Demonstrates:
    - Pareto front exploration
    - Trade-off analysis between objectives
    - Finding balanced solutions
    """
    print("\n" + "=" * 60)
    print("Example 5: Multi-Objective Optimization")
    print("=" * 60)
    
    # Setup
    db = DESDatabase()
    df = db.export_to_dataframe()
    if df.empty:
        db.insert_sample_data()
        df = db.export_to_dataframe()
    
    model = DESExtractionModel()
    X = model.prepare_features(df)
    y = df["li_extraction_rate"].values
    model.train_with_cv(X, y)
    
    optimizer = DESOptimizer(model, db)
    
    # Pareto optimization
    print("\nRunning multi-objective optimization (50 trials)...")
    pareto_results = optimizer.pareto_optimization(
        objectives=["extraction_rate", "selectivity"],
        n_trials=50,
    )
    
    print(f"\nPareto front contains {len(pareto_results)} solutions:")
    print("-" * 60)
    
    for i, sol in enumerate(pareto_results[:10]):
        objs = sol["objectives"]
        print(f"\nSolution {i+1}:")
        print(f"  DES: {sol['hbd_name']} + {sol['hba_name']}")
        print(f"  Molar ratio: {sol['molar_ratio']:.1f}")
        print(f"  Temperature: {sol['temperature']:.0f}°C")
        for obj, val in objs.items():
            print(f"  {obj}: {val:.2f}")
    
    db.close()
    print("\nExample 5 complete!")


def example_6_feature_importance():
    """
    Example 6: Feature importance analysis.
    
    Demonstrates:
    - Extracting feature importances from trained model
    - Interpreting which factors most affect extraction
    - Understanding model decisions
    """
    print("\n" + "=" * 60)
    print("Example 6: Feature Importance Analysis")
    print("=" * 60)
    
    # Setup and train
    db = DESDatabase()
    df = db.export_to_dataframe()
    if df.empty:
        db.insert_sample_data()
        df = db.export_to_dataframe()
    
    model = DESExtractionModel()
    X = model.prepare_features(df)
    y = df["li_extraction_rate"].values
    model.train_with_cv(X, y)
    
    # Get feature importance
    importance = model.feature_importance()
    
    print("\nFeature Importance Ranking:")
    print("-" * 50)
    print(f"{'Feature':<35} {'Importance':>10}")
    print("-" * 50)
    
    for name, imp in importance:
        bar = "█" * int(imp * 50)
        print(f"{name:<35} {imp:>10.4f} {bar}")
    
    # Group features by category
    print("\n" + "=" * 50)
    print("Feature Categories Summary:")
    
    categories = {
        "HBD Molecular": [k for k, _ in importance if k.startswith("hbd_") and not k.startswith("hbd_hba")],
        "HBA Molecular": [k for k, _ in importance if k.startswith("hba_")],
        "Interaction": [k for k, _ in importance if "diff" in k or "compat" in k or "acid_base" in k],
        "H-bonding": [k for k, _ in importance if "h_bond" in k],
        "Experimental": [k for k, _ in importance if k in ["temperature", "time_hours", "solid_liquid_ratio", "stirring_speed", "particle_size"]],
        "Derived": [k for k, _ in importance if "interaction" in k or "ratio" in k],
    }
    
    for cat, features in categories.items():
        total_imp = sum(imp for name, imp in importance if name in features)
        print(f"  {cat}: {total_imp:.4f} ({total_imp*100:.1f}%)")
    
    db.close()
    print("\nExample 6 complete!")


def example_7_batch_screening():
    """
    Example 7: Batch prediction for DES screening.
    
    Demonstrates:
    - Screening multiple DES combinations efficiently
    - Ranking candidates by predicted performance
    - Identifying promising formulations for experimental validation
    """
    print("\n" + "=" * 60)
    print("Example 7: Batch DES Screening")
    print("=" * 60)
    
    # Setup
    db = DESDatabase()
    df = db.export_to_dataframe()
    if df.empty:
        db.insert_sample_data()
        df = db.export_to_dataframe()
    
    model = DESExtractionModel()
    X = model.prepare_features(df)
    y = df["li_extraction_rate"].values
    model.train_with_cv(X, y)
    
    # Define screening grid
    hbd_list = list(COMMON_HBDS.keys())[:6]  # Top 6 HBDs
    hba_list = list(COMMON_HBAS.keys())[:3]  # Top 3 HBAs
    ratios = [0.5, 1.0, 1.5, 2.0]
    temperatures = [60, 80]
    
    print(f"\nScreening {len(hbd_list)} HBDs × {len(hba_list)} HBAs × "
          f"{len(ratios)} ratios × {len(temperatures)} temps = "
          f"{len(hbd_list) * len(hba_list) * len(ratios) * len(temperatures)} combinations")
    
    results = []
    
    for hbd_name in hbd_list:
        for hba_name in hba_list:
            for ratio in ratios:
                for temp in temperatures:
                    try:
                        des_features = {
                            "hbd_smiles": COMMON_HBDS[hbd_name]["smiles"],
                            "hba_smiles": COMMON_HBAS[hba_name]["smiles"],
                            "molar_ratio": ratio,
                            "water_content": 5.0,
                        }
                        
                        exp_conditions = {
                            "temperature": temp,
                            "time_hours": 4.0,
                            "solid_liquid_ratio": 0.02,
                            "stirring_speed": 200.0,
                            "particle_size": 100.0,
                        }
                        
                        li_rate = model.predict(des_features, exp_conditions)
                        selectivity = model.predict_selectivity(des_features, exp_conditions)
                        
                        results.append({
                            "hbd": hbd_name,
                            "hba": hba_name,
                            "ratio": ratio,
                            "temperature": temp,
                            "li_extraction": li_rate,
                            "li_co_selectivity": selectivity["li_selectivity_over_co"],
                        })
                    except Exception as e:
                        continue
    
    # Sort by extraction rate
    results.sort(key=lambda x: x["li_extraction"], reverse=True)
    
    print("\nTop 10 DES Formulations:")
    print("-" * 80)
    print(f"{'Rank':<5} {'HBD':<18} {'HBA':<15} {'Ratio':<7} {'Temp':<6} "
          f"{'Li Ext%':<8} {'Li/Co Sel':<10}")
    print("-" * 80)
    
    for i, r in enumerate(results[:10]):
        print(f"{i+1:<5} {r['hbd']:<18} {r['hba']:<15} {r['ratio']:<7.1f} "
              f"{r['temperature']:<6} {r['li_extraction']:<8.1f} "
              f"{r['li_co_selectivity']:<10.2f}")
    
    # Summary statistics
    all_rates = [r["li_extraction"] for r in results]
    print(f"\nScreening Summary:")
    print(f"  Total combinations screened: {len(results)}")
    print(f"  Mean extraction rate: {np.mean(all_rates):.1f}%")
    print(f"  Best extraction rate: {np.max(all_rates):.1f}%")
    print(f"  Combinations >90%: {sum(1 for r in all_rates if r > 90)}")
    print(f"  Combinations >80%: {sum(1 for r in all_rates if r > 80)}")
    
    db.close()
    print("\nExample 7 complete!")


def main():
    """Run all examples or a specific one."""
    examples = {
        1: example_1_initialize_database,
        2: example_2_train_model,
        3: example_3_predict_extraction,
        4: example_4_optimize_extraction,
        5: example_5_multi_objective_optimization,
        6: example_6_feature_importance,
        7: example_7_batch_screening,
    }
    
    if len(sys.argv) > 1:
        try:
            example_num = int(sys.argv[1])
            if example_num in examples:
                examples[example_num]()
            else:
                print(f"Example {example_num} not found. Available: {list(examples.keys())}")
        except ValueError:
            print("Usage: python example_usage.py [example_number]")
            print("Examples: 1-7")
    else:
        # Run all examples
        print("Running all examples...\n")
        for num, func in examples.items():
            try:
                func()
            except Exception as e:
                print(f"\nExample {num} failed: {e}")
        
        print("\n" + "=" * 60)
        print("All examples complete!")
        print("=" * 60)


if __name__ == "__main__":
    main()
