"""
Main Application for DES Lithium Extraction Prediction.

This module provides the primary interface for the DES Lithium Extraction
Prediction System. It integrates the database, descriptor calculator,
prediction model, and optimizer into a cohesive application with both
programmatic API and interactive command-line interface.

The application supports the full workflow:
1. Database initialization and management
2. DES recipe and experiment data entry
3. Model training and evaluation
4. Prediction for new DES formulations
5. Optimization of DES recipes
6. Report generation and data export
"""

import os
import sys
import json
import logging
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple

import numpy as np
import pandas as pd

from config import (
    DATABASE_PATH, MODEL_PATH, MODEL_DIR,
    COMMON_HBDS, COMMON_HBAS, DEFAULT_OPTIMIZATION_CONSTRAINTS
)
from database import DESDatabase
from descriptors import DescriptorCalculator
from model import DESExtractionModel
from optimizer import DESOptimizer

logger = logging.getLogger(__name__)


class DESLithiumExtractionApp:
    """
    Main application class for DES lithium extraction prediction.
    
    Integrates all components into a unified interface for:
    - Managing DES experimental data
    - Training and using prediction models
    - Optimizing DES formulations
    - Generating reports and exporting data
    """
    
    def __init__(self, db_path: str = DATABASE_PATH, model_path: str = MODEL_PATH):
        """
        Initialize the application.
        
        Args:
            db_path: Path to SQLite database
            model_path: Path to saved model file
        """
        self.db_path = db_path
        self.model_path = model_path
        self.database = None
        self.model = None
        self.optimizer = None
        self.descriptor_calc = DescriptorCalculator()
        self.is_initialized = False
    
    def initialize(self, load_model: bool = True, insert_sample: bool = True):
        """
        Set up database and load/create models.
        
        Args:
            load_model: Whether to load existing model or create new one
            insert_sample: Whether to insert sample data into empty database
        """
        logger.info("Initializing DES Lithium Extraction Application...")
        
        # Initialize database
        self.database = DESDatabase(self.db_path)
        logger.info("Database initialized")
        
        # Insert sample data if database is empty
        if insert_sample:
            df = self.database.export_to_dataframe()
            if df.empty:
                logger.info("Database is empty, inserting sample data...")
                self.database.insert_sample_data()
        
        # Initialize or load model
        if load_model and os.path.exists(self.model_path):
            try:
                self.model = DESExtractionModel()
                self.model.load_model(self.model_path)
                logger.info("Model loaded from disk")
            except Exception as e:
                logger.warning(f"Could not load model: {e}. Creating new model.")
                self.model = DESExtractionModel()
        else:
            self.model = DESExtractionModel()
            logger.info("New model created")
        
        # Initialize optimizer
        self.optimizer = DESOptimizer(self.model, self.database)
        
        self.is_initialized = True
        logger.info("Application initialized successfully")
    
    def add_des_recipe(self, hbd_name: str, hbd_smiles: str,
                       hba_name: str, hba_smiles: str,
                       molar_ratio: float, water_content: float = 0.0) -> int:
        """
        Add a new DES recipe to the database.
        
        Args:
            hbd_name: Name of hydrogen bond donor
            hbd_smiles: SMILES string of HBD
            hba_name: Name of hydrogen bond acceptor
            hba_smiles: SMILES string of HBA
            molar_ratio: Molar ratio of HBD to HBA
            water_content: Water content percentage
            
        Returns:
            int: ID of the inserted DES recipe
        """
        if not self.is_initialized:
            self.initialize()
        
        des_id = self.database.insert_des(
            hbd_name=hbd_name,
            hbd_smiles=hbd_smiles,
            hba_name=hba_name,
            hba_smiles=hba_smiles,
            molar_ratio=molar_ratio,
            water_content=water_content
        )
        
        return des_id
    
    def add_experiment(self, des_id: int, conditions: Dict) -> int:
        """
        Add a new experiment to the database.
        
        Args:
            des_id: Foreign key to DES recipe
            conditions: Dictionary with experiment parameters:
                - temperature, time_hours, solid_liquid_ratio
                - stirring_speed, particle_size, battery_type
                
        Returns:
            int: ID of the inserted experiment
        """
        if not self.is_initialized:
            self.initialize()
        
        exp_id = self.database.insert_experiment(
            des_id=des_id,
            temperature=conditions.get("temperature", 60.0),
            time_hours=conditions.get("time_hours", 4.0),
            solid_liquid_ratio=conditions.get("solid_liquid_ratio", 0.02),
            stirring_speed=conditions.get("stirring_speed", 200.0),
            particle_size=conditions.get("particle_size", 100.0),
            battery_type=conditions.get("battery_type", "LCO")
        )
        
        return exp_id
    
    def add_result(self, experiment_id: int, results: Dict) -> int:
        """
        Add extraction results for an experiment.
        
        Args:
            experiment_id: Foreign key to experiment
            results: Dictionary with result values:
                - li_extraction_rate, co_extraction_rate, ni_extraction_rate
                - mn_extraction_rate, li_selectivity_over_co, li_selectivity_over_ni
                - purity
                
        Returns:
            int: ID of the inserted result
        """
        if not self.is_initialized:
            self.initialize()
        
        result_id = self.database.insert_result(
            experiment_id=experiment_id,
            li_extraction_rate=results.get("li_extraction_rate", 0.0),
            co_extraction_rate=results.get("co_extraction_rate", 0.0),
            ni_extraction_rate=results.get("ni_extraction_rate", 0.0),
            mn_extraction_rate=results.get("mn_extraction_rate", 0.0),
            li_selectivity_over_co=results.get("li_selectivity_over_co", 0.0),
            li_selectivity_over_ni=results.get("li_selectivity_over_ni", 0.0),
            purity=results.get("purity", 0.0)
        )
        
        return result_id
    
    def predict_extraction(self, hbd_smiles: str, hba_smiles: str,
                          molar_ratio: float, temperature: float,
                          time: float, sl_ratio: float,
                          water_content: float = 5.0) -> Dict[str, float]:
        """
        Predict Li extraction rate for a given DES and conditions.
        
        Args:
            hbd_smiles: SMILES of HBD
            hba_smiles: SMILES of HBA
            molar_ratio: HBD:HBA molar ratio
            temperature: Extraction temperature (°C)
            time: Extraction time (hours)
            sl_ratio: Solid-liquid ratio (g/mL)
            water_content: Water content (%)
            
        Returns:
            dict: Prediction results including extraction rates and selectivity
        """
        if not self.is_initialized:
            self.initialize()
        
        if not self.model.is_fitted:
            raise RuntimeError("Model must be trained before prediction. Run train_model() first.")
        
        des_features = {
            "hbd_smiles": hbd_smiles,
            "hba_smiles": hba_smiles,
            "molar_ratio": molar_ratio,
            "water_content": water_content,
        }
        
        exp_conditions = {
            "temperature": temperature,
            "time_hours": time,
            "solid_liquid_ratio": sl_ratio,
            "stirring_speed": 200.0,
            "particle_size": 100.0,
        }
        
        li_rate = self.model.predict(des_features, exp_conditions)
        selectivity = self.model.predict_selectivity(des_features, exp_conditions)
        
        return {
            "li_extraction_rate": round(li_rate, 2),
            **selectivity,
        }
    
    def find_best_des_for_conditions(self, target_extraction: float = 95.0,
                                     temperature_range: Tuple[float, float] = (20, 80)) -> Dict:
        """
        Find the best DES formulation for given conditions.
        
        Searches through available DES combinations to find the one
        that best meets the target extraction rate.
        
        Args:
            target_extraction: Target Li extraction rate (%)
            temperature_range: (min, max) temperature range to search
            
        Returns:
            dict: Best DES formulation and predicted performance
        """
        if not self.is_initialized:
            self.initialize()
        
        best_result = None
        best_rate = -1
        
        # Search through HBD/HBA combinations
        for hbd_key, hbd_info in COMMON_HBDS.items():
            for hba_key, hba_info in COMMON_HBAS.items():
                for molar_ratio in [0.5, 1.0, 1.5, 2.0, 2.5]:
                    for temp in [temperature_range[0], 
                                 (temperature_range[0] + temperature_range[1]) / 2,
                                 temperature_range[1]]:
                        
                        try:
                            result = self.predict_extraction(
                                hbd_smiles=hbd_info["smiles"],
                                hba_smiles=hba_info["smiles"],
                                molar_ratio=molar_ratio,
                                temperature=temp,
                                time=4.0,
                                sl_ratio=0.02,
                            )
                            
                            if result["li_extraction_rate"] > best_rate:
                                best_rate = result["li_extraction_rate"]
                                best_result = {
                                    "hbd_name": hbd_key,
                                    "hba_name": hba_key,
                                    "molar_ratio": molar_ratio,
                                    "temperature": temp,
                                    **result,
                                }
                        except Exception:
                            continue
        
        return best_result
    
    def optimize_des_recipe(self, objective: str = "extraction_rate",
                            constraints: Optional[Dict] = None) -> Dict:
        """
        Optimize DES recipe using Bayesian optimization.
        
        Args:
            objective: Optimization objective ('extraction_rate', 'selectivity')
            constraints: Optional constraint dictionary
            
        Returns:
            dict: Optimal DES recipe and conditions
        """
        if not self.is_initialized:
            self.initialize()
        
        if objective == "extraction_rate":
            result = self.optimizer.optimize_extraction_rate(
                constraints=constraints or DEFAULT_OPTIMIZATION_CONSTRAINTS
            )
        elif objective == "selectivity":
            result = self.optimizer.optimize_selectivity()
        else:
            raise ValueError(f"Unknown objective: {objective}")
        
        return result
    
    def train_model(self, model_type: str = "xgboost", use_cv: bool = True) -> Dict:
        """
        Train the prediction model on database data.
        
        Args:
            model_type: Type of model to train
            use_cv: Whether to use cross-validation
            
        Returns:
            dict: Training metrics
        """
        if not self.is_initialized:
            self.initialize()
        
        # Get data from database
        df = self.database.export_to_dataframe()
        
        if df.empty:
            raise ValueError("No data in database. Add experiments first.")
        
        # Prepare features
        X = self.model.prepare_features(df)
        y = df["li_extraction_rate"].values
        
        # Split data
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train model
        if use_cv:
            metrics = self.model.train_with_cv(X_train, y_train)
        else:
            metrics = self.model.train(X_train, y_train)
        
        # Evaluate on test set
        test_metrics = self.model.evaluate(X_test, y_test)
        metrics.update(test_metrics)
        
        # Save model
        os.makedirs(MODEL_DIR, exist_ok=True)
        self.model.save_model(self.model_path)
        
        # Reinitialize optimizer with new model
        self.optimizer = DESOptimizer(self.model, self.database)
        
        return metrics
    
    def evaluate_model(self) -> Dict:
        """
        Evaluate the current model on all available data.
        
        Returns:
            dict: Evaluation metrics
        """
        if not self.is_initialized:
            self.initialize()
        
        if not self.model.is_fitted:
            raise RuntimeError("Model must be trained first.")
        
        df = self.database.export_to_dataframe()
        X = self.model.prepare_features(df)
        y = df["li_extraction_rate"].values
        
        return self.model.evaluate(X, y)
    
    def generate_report(self, output_path: Optional[str] = None) -> str:
        """
        Generate a comprehensive report of the system state.
        
        Args:
            output_path: Path to save report (default: prints to console)
            
        Returns:
            str: Report text
        """
        if not self.is_initialized:
            self.initialize()
        
        report_lines = []
        report_lines.append("=" * 60)
        report_lines.append("DES Lithium Extraction Prediction System Report")
        report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("=" * 60)
        
        # Database summary
        df = self.database.export_to_dataframe()
        report_lines.append(f"\nDatabase Summary:")
        report_lines.append(f"  Total experiments: {len(df)}")
        report_lines.append(f"  Unique DES recipes: {df['des_id'].nunique()}")
        report_lines.append(f"  HBD types: {df['hbd_name'].nunique()}")
        report_lines.append(f"  HBA types: {df['hba_name'].nunique()}")
        
        # Extraction statistics
        report_lines.append(f"\nExtraction Statistics:")
        report_lines.append(f"  Li extraction rate: {df['li_extraction_rate'].mean():.1f} ± {df['li_extraction_rate'].std():.1f}%")
        report_lines.append(f"  Min: {df['li_extraction_rate'].min():.1f}%")
        report_lines.append(f"  Max: {df['li_extraction_rate'].max():.1f}%")
        
        # Model performance
        if self.model.is_fitted:
            importance = self.model.feature_importance()
            report_lines.append(f"\nTop 10 Feature Importances:")
            for name, imp in importance[:10]:
                report_lines.append(f"  {name}: {imp:.4f}")
        
        # Best DES recipes
        report_lines.append(f"\nTop 5 DES Recipes by Li Extraction Rate:")
        top_df = df.nlargest(5, "li_extraction_rate")
        for _, row in top_df.iterrows():
            report_lines.append(
                f"  {row['hbd_name']} + {row['hba_name']} "
                f"(ratio={row['molar_ratio']:.1f}, T={row['temperature']}°C): "
                f"{row['li_extraction_rate']:.1f}%"
            )
        
        report = "\n".join(report_lines)
        
        if output_path:
            with open(output_path, "w") as f:
                f.write(report)
            logger.info(f"Report saved to {output_path}")
        
        return report
    
    def export_data(self, output_path: str, format: str = "csv"):
        """
        Export database to file.
        
        Args:
            output_path: Output file path
            format: Export format ('csv', 'json', 'excel')
        """
        if not self.is_initialized:
            self.initialize()
        
        df = self.database.export_to_dataframe()
        
        if format == "csv":
            df.to_csv(output_path, index=False)
        elif format == "json":
            df.to_json(output_path, orient="records", indent=2)
        elif format == "excel":
            df.to_excel(output_path, index=False)
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        logger.info(f"Data exported to {output_path}")
    
    def run_cli(self):
        """Run interactive command-line interface."""
        print("=" * 60)
        print("DES Lithium Extraction Prediction System")
        print("=" * 60)
        print("\nCommands: init, add_des, add_exp, predict, optimize, "
              "search, report, export, train, evaluate, quit\n")
        
        if not self.is_initialized:
            print("Initializing system...")
            self.initialize()
            print("System initialized.\n")
        
        while True:
            try:
                cmd = input("DES> ").strip().lower()
                
                if cmd == "quit" or cmd == "exit" or cmd == "q":
                    print("Goodbye!")
                    break
                
                elif cmd == "init":
                    self.initialize()
                    print("System initialized.")
                
                elif cmd == "add_des":
                    self._cli_add_des()
                
                elif cmd == "add_exp":
                    self._cli_add_exp()
                
                elif cmd == "predict":
                    self._cli_predict()
                
                elif cmd == "optimize":
                    self._cli_optimize()
                
                elif cmd == "search":
                    self._cli_search()
                
                elif cmd == "report":
                    report = self.generate_report()
                    print(report)
                
                elif cmd == "export":
                    path = input("Output path [data.csv]: ").strip() or "data.csv"
                    fmt = input("Format [csv]: ").strip() or "csv"
                    self.export_data(path, fmt)
                    print(f"Data exported to {path}")
                
                elif cmd == "train":
                    model_type = input("Model type [xgboost]: ").strip() or "xgboost"
                    print("Training model...")
                    metrics = self.train_model(model_type)
                    print(f"Training complete: {metrics}")
                
                elif cmd == "evaluate":
                    if self.model.is_fitted:
                        metrics = self.evaluate_model()
                        print(f"Evaluation: {metrics}")
                    else:
                        print("Model not trained. Run 'train' first.")
                
                elif cmd == "help" or cmd == "":
                    print("\nAvailable commands:")
                    print("  init      - Initialize/reinitialize system")
                    print("  add_des   - Add a new DES recipe")
                    print("  add_exp   - Add a new experiment")
                    print("  predict   - Predict extraction rate")
                    print("  optimize  - Optimize DES recipe")
                    print("  search    - Search database")
                    print("  report    - Generate system report")
                    print("  export    - Export data to file")
                    print("  train     - Train prediction model")
                    print("  evaluate  - Evaluate current model")
                    print("  quit      - Exit the application\n")
                
                else:
                    print(f"Unknown command: {cmd}. Type 'help' for available commands.")
            
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")
    
    def _cli_add_des(self):
        """CLI handler for adding DES recipes."""
        print("\nAvailable HBDs:")
        for key, info in COMMON_HBDS.items():
            print(f"  {key}: {info['name']} ({info['smiles']})")
        print("\nAvailable HBAs:")
        for key, info in COMMON_HBAS.items():
            print(f"  {key}: {info['name']} ({info['smiles']})")
        
        hbd = input("\nHBD name (or SMILES): ").strip()
        hbd_smiles = COMMON_HBDS.get(hbd, {}).get("smiles", hbd)
        
        hba = input("HBA name (or SMILES): ").strip()
        hba_smiles = COMMON_HBAS.get(hba, {}).get("smiles", hba)
        
        ratio = float(input("Molar ratio (HBD:HBA) [1.0]: ").strip() or "1.0")
        water = float(input("Water content % [0]: ").strip() or "0")
        
        des_id = self.add_des_recipe(hbd, hbd_smiles, hba, hba_smiles, ratio, water)
        print(f"DES recipe added with ID: {des_id}")
    
    def _cli_add_exp(self):
        """CLI handler for adding experiments."""
        des_id = int(input("DES recipe ID: ").strip())
        temp = float(input("Temperature °C [60]: ").strip() or "60")
        time_h = float(input("Time hours [4]: ").strip() or "4")
        sl = float(input("S/L ratio (g/mL) [0.02]: ").strip() or "0.02")
        batt = input("Battery type [LCO]: ").strip() or "LCO"
        
        exp_id = self.add_experiment(des_id, {
            "temperature": temp,
            "time_hours": time_h,
            "solid_liquid_ratio": sl,
            "battery_type": batt,
        })
        print(f"Experiment added with ID: {exp_id}")
    
    def _cli_predict(self):
        """CLI handler for predictions."""
        print("\nAvailable HBDs:")
        for key, info in COMMON_HBDS.items():
            print(f"  {key}: {info['name']}")
        print("\nAvailable HBAs:")
        for key, info in COMMON_HBAS.items():
            print(f"  {key}: {info['name']}")
        
        hbd = input("\nHBD: ").strip()
        hbd_smiles = COMMON_HBDS.get(hbd, {}).get("smiles", hbd)
        
        hba = input("HBA: ").strip()
        hba_smiles = COMMON_HBAS.get(hba, {}).get("smiles", hba)
        
        ratio = float(input("Molar ratio [1.0]: ").strip() or "1.0")
        temp = float(input("Temperature °C [80]: ").strip() or "80")
        time_h = float(input("Time hours [4]: ").strip() or "4")
        sl = float(input("S/L ratio [0.02]: ").strip() or "0.02")
        
        result = self.predict_extraction(hbd_smiles, hba_smiles, ratio, temp, time_h, sl)
        
        print("\nPrediction Results:")
        for key, value in result.items():
            print(f"  {key}: {value}")
    
    def _cli_optimize(self):
        """CLI handler for optimization."""
        obj = input("Objective [extraction_rate/selectivity]: ").strip() or "extraction_rate"
        n_trials = int(input("Number of trials [50]: ").strip() or "50")
        
        print(f"\nOptimizing for {obj}...")
        result = self.optimize_des_recipe(obj)
        
        print("\nOptimal Conditions:")
        for key, value in result.items():
            print(f"  {key}: {value}")
    
    def _cli_search(self):
        """CLI handler for database search."""
        print("\nSearch by:")
        print("  1. HBD name")
        print("  2. HBA name")
        print("  3. Extraction rate range")
        
        choice = input("Choice [1]: ").strip() or "1"
        
        if choice == "1":
            hbd = input("HBD name: ").strip()
            df = self.database.query_by_hbd(hbd)
        elif choice == "2":
            hba = input("HBA name: ").strip()
            df = self.database.query_by_hba(hba)
        elif choice == "3":
            min_r = float(input("Min extraction rate: ").strip())
            max_r = float(input("Max extraction rate: ").strip())
            df = self.database.query_by_extraction_rate(min_r, max_r)
        else:
            print("Invalid choice")
            return
        
        print(f"\nFound {len(df)} results:")
        if not df.empty:
            print(df.to_string())


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    
    app = DESLithiumExtractionApp()
    
    if len(sys.argv) > 1 and sys.argv[1] == "--cli":
        app.run_cli()
    else:
        print("Use --cli flag for interactive mode.")
        print("Or import and use programmatically:")
        print("  from app import DESLithiumExtractionApp")
        print("  app = DESLithiumExtractionApp()")
        print("  app.initialize()")
