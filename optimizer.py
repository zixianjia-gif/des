"""
Bayesian Optimization for DES Recipe Optimization.

This module uses Optuna to optimize DES formulations for lithium extraction
from spent lithium-ion batteries. It supports single-objective optimization
(maximize extraction rate or selectivity) and multi-objective optimization
(Pareto front exploration).

The optimizer works by:
1. Sampling DES compositions and experimental conditions
2. Using the trained ML model to predict outcomes
3. Guiding the search toward promising regions using Bayesian optimization
4. Returning optimal or Pareto-optimal solutions
"""

import logging
from typing import Dict, List, Tuple, Optional, Any
import numpy as np

try:
    import optuna
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False

from config import DEFAULT_OPTIMIZATION_CONSTRAINTS
from descriptors import DescriptorCalculator

logger = logging.getLogger(__name__)


class DESOptimizer:
    """
    Bayesian optimization for DES recipe and condition optimization.
    
    Uses Optuna's TPE (Tree-structured Parzen Estimator) sampler to
    efficiently search the high-dimensional space of DES compositions
    and experimental conditions.
    
    The optimizer can:
    - Maximize lithium extraction rate
    - Maximize Li selectivity over transition metals
    - Find Pareto-optimal trade-offs between objectives
    - Suggest new experiments to improve the model
    """
    
    def __init__(self, model, database):
        """
        Initialize the optimizer.
        
        Args:
            model: Trained DESExtractionModel instance
            database: DESDatabase instance for accessing DES recipes
        """
        if not OPTUNA_AVAILABLE:
            raise ImportError("Optuna is required. Install with: pip install optuna")
        
        self.model = model
        self.database = database
        self.descriptor_calc = DescriptorCalculator()
        self.best_result = None
        self.study = None
        self.pareto_front = None
        
        # Available HBDs and HBAs from config
        from config import COMMON_HBDS, COMMON_HBAS
        self.hbds = COMMON_HBDS
        self.hbas = COMMON_HBAS
    
    def optimize_extraction_rate(self, target_rate: float = 95.0,
                                  constraints: Optional[Dict] = None,
                                  n_trials: int = 100) -> Dict[str, Any]:
        """
        Find optimal DES for maximum Li extraction rate.
        
        Uses Bayesian optimization to search the space of:
        - HBD selection (categorical)
        - HBA selection (categorical)
        - Molar ratio (continuous)
        - Water content (continuous)
        - Temperature (continuous)
        - Extraction time (continuous)
        - Solid-liquid ratio (continuous)
        
        Subject to constraints on viscosity, cost, selectivity, etc.
        
        Args:
            target_rate: Target extraction rate (%)
            constraints: Optional constraint dictionary:
                - max_viscosity: Maximum allowed viscosity (cP)
                - min_selectivity: Minimum Li/Co selectivity
                - temperature_range: (min, max) temperature
                - time_range: (min, max) extraction time
            n_trials: Number of optimization trials
            
        Returns:
            dict: Optimal conditions and predicted performance
        """
        if constraints is None:
            constraints = {}
        
        temp_range = constraints.get("temperature_range", (25, 90))
        time_range = constraints.get("time_range", (0.5, 24))
        sl_range = constraints.get("sl_ratio_range", (0.01, 0.1))
        water_range = constraints.get("water_content_range", (0, 30))
        max_viscosity = constraints.get("max_viscosity", 500)
        min_selectivity = constraints.get("min_selectivity", 0)
        
        def objective(trial):
            # Sample HBD and HBA
            hbd_name = trial.choice("hbd", list(self.hbds.keys()))
            hba_name = trial.choice("hba", list(self.hbas.keys()))
            
            hbd_smiles = self.hbds[hbd_name]["smiles"]
            hba_smiles = self.hbas[hba_name]["smiles"]
            
            # Sample continuous parameters
            molar_ratio = trial.suggest_float("molar_ratio", 0.5, 3.0)
            water_content = trial.suggest_float("water_content", water_range[0], water_range[1])
            temperature = trial.suggest_float("temperature", temp_range[0], temp_range[1])
            time_hours = trial.suggest_float("time_hours", time_range[0], time_range[1])
            sl_ratio = trial.suggest_float("sl_ratio", sl_range[0], sl_range[1])
            
            # Check viscosity constraint
            viscosity = self.descriptor_calc.calculate_viscosity_estimate(
                hbd_smiles, hba_smiles, molar_ratio
            )
            if viscosity > max_viscosity:
                return -1000  # Penalty for violating constraint
            
            # Prepare features for prediction
            des_features = {
                "hbd_smiles": hbd_smiles,
                "hba_smiles": hba_smiles,
                "molar_ratio": molar_ratio,
                "water_content": water_content,
            }
            exp_conditions = {
                "temperature": temperature,
                "time_hours": time_hours,
                "solid_liquid_ratio": sl_ratio,
                "stirring_speed": 200,
                "particle_size": 100,
            }
            
            # Predict extraction rate
            try:
                li_rate = self.model.predict(des_features, exp_conditions)
            except Exception:
                return -1000
            
            # Check selectivity constraint
            if min_selectivity > 0:
                selectivity = self.model.predict_selectivity(des_features, exp_conditions)
                if selectivity["li_selectivity_over_co"] < min_selectivity:
                    return -500  # Penalty for low selectivity
            
            # Objective: maximize extraction rate (minimize negative)
            # Also reward proximity to target rate
            score = li_rate
            
            # Bonus for reaching target
            if li_rate >= target_rate:
                score += 10
            
            return score
        
        # Create and run optimization study
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42)
        )
        
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        
        self.study = study
        self.best_result = {
            "hbd_name": study.best_params["hbd"],
            "hba_name": study.best_params["hba"],
            "molar_ratio": study.best_params["molar_ratio"],
            "water_content": study.best_params["water_content"],
            "temperature": study.best_params["temperature"],
            "time_hours": study.best_params["time_hours"],
            "sl_ratio": study.best_params["sl_ratio"],
            "predicted_extraction_rate": study.best_value,
            "n_trials": n_trials,
        }
        
        logger.info(f"Optimization complete. Best extraction rate: {study.best_value:.2f}%")
        logger.info(f"Best DES: {self.best_result['hbd_name']} + {self.best_result['hba_name']}")
        
        return self.best_result
    
    def optimize_selectivity(self, target_metal: str = "Co",
                             min_selectivity: float = 10.0,
                             n_trials: int = 100) -> Dict[str, Any]:
        """
        Maximize Li selectivity over a target metal.
        
        Selectivity is crucial for producing high-purity lithium products.
        This optimization prioritizes selectivity while maintaining
        reasonable extraction rates.
        
        Args:
            target_metal: Metal to maximize selectivity against ('Co', 'Ni', 'Mn')
            min_selectivity: Minimum acceptable selectivity ratio
            n_trials: Number of optimization trials
            
        Returns:
            dict: Optimal conditions for selectivity
        """
        def objective(trial):
            # Sample DES composition
            hbd_name = trial.choice("hbd", list(self.hbds.keys()))
            hba_name = trial.choice("hba", list(self.hbas.keys()))
            
            hbd_smiles = self.hbds[hbd_name]["smiles"]
            hba_smiles = self.hbas[hba_name]["smiles"]
            
            molar_ratio = trial.suggest_float("molar_ratio", 0.5, 3.0)
            water_content = trial.suggest_float("water_content", 0, 30)
            temperature = trial.suggest_float("temperature", 25, 90)
            time_hours = trial.suggest_float("time_hours", 0.5, 24)
            sl_ratio = trial.suggest_float("sl_ratio", 0.01, 0.1)
            
            des_features = {
                "hbd_smiles": hbd_smiles,
                "hba_smiles": hba_smiles,
                "molar_ratio": molar_ratio,
                "water_content": water_content,
            }
            exp_conditions = {
                "temperature": temperature,
                "time_hours": time_hours,
                "solid_liquid_ratio": sl_ratio,
                "stirring_speed": 200,
                "particle_size": 100,
            }
            
            try:
                selectivity_result = self.model.predict_selectivity(des_features, exp_conditions)
            except Exception:
                return -1000
            
            # Get selectivity for target metal
            if target_metal == "Co":
                sel = selectivity_result["li_selectivity_over_co"]
                li_rate = selectivity_result["li_extraction_rate"]
            elif target_metal == "Ni":
                sel = selectivity_result["li_selectivity_over_ni"]
                li_rate = selectivity_result["li_extraction_rate"]
            else:
                sel = selectivity_result.get(f"li_selectivity_over_{target_metal.lower()}", 1)
                li_rate = selectivity_result["li_extraction_rate"]
            
            # Penalize low extraction rates (need some extraction to be useful)
            if li_rate < 50:
                return -500
            
            # Objective: maximize selectivity with minimum extraction rate
            score = sel
            
            # Bonus for high extraction rate
            if li_rate > 80:
                score += 5
            
            return score
        
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42)
        )
        
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        
        result = {
            "hbd_name": study.best_params["hbd"],
            "hba_name": study.best_params["hba"],
            "molar_ratio": study.best_params["molar_ratio"],
            "water_content": study.best_params["water_content"],
            "temperature": study.best_params["temperature"],
            "time_hours": study.best_params["time_hours"],
            "sl_ratio": study.best_params["sl_ratio"],
            "target_metal": target_metal,
            "predicted_selectivity": study.best_value,
            "n_trials": n_trials,
        }
        
        logger.info(f"Selectivity optimization complete: {study.best_value:.2f}")
        
        return result
    
    def suggest_experiments(self, n_suggestions: int = 5) -> List[Dict[str, Any]]:
        """
        Suggest next experiments to run based on optimization results.
        
        Uses the optimization study to find diverse, promising experimental
        conditions that could improve the model or lead to better results.
        
        Args:
            n_suggestions: Number of experiment suggestions
            
        Returns:
            list: Suggested experiment conditions
        """
        if self.study is None:
            # Run a quick optimization first
            self.optimize_extraction_rate(n_trials=50)
        
        # Get top trials from the study
        trials = sorted(self.study.trials, key=lambda t: t.value if t.value else -1000, reverse=True)
        
        suggestions = []
        seen = set()
        
        for trial in trials:
            if trial.value is None or trial.value < 0:
                continue
            
            key = (trial.params.get("hbd"), trial.params.get("hba"),
                   round(trial.params.get("molar_ratio", 0), 1))
            
            if key in seen:
                continue
            
            seen.add(key)
            
            suggestion = {
                "hbd_name": trial.params.get("hbd"),
                "hba_name": trial.params.get("hba"),
                "hbd_smiles": self.hbds.get(trial.params.get("hbd"), {}).get("smiles", ""),
                "hba_smiles": self.hbas.get(trial.params.get("hba"), {}).get("smiles", ""),
                "molar_ratio": trial.params.get("molar_ratio"),
                "water_content": trial.params.get("water_content"),
                "temperature": trial.params.get("temperature"),
                "time_hours": trial.params.get("time_hours"),
                "sl_ratio": trial.params.get("sl_ratio"),
                "predicted_extraction_rate": trial.value,
            }
            
            suggestions.append(suggestion)
            
            if len(suggestions) >= n_suggestions:
                break
        
        return suggestions
    
    def pareto_optimization(self, objectives: Optional[List[str]] = None,
                            n_trials: int = 100) -> List[Dict[str, Any]]:
        """
        Multi-objective optimization for Pareto front exploration.
        
        Finds solutions that represent optimal trade-offs between
        conflicting objectives (e.g., extraction rate vs selectivity vs cost).
        
        Args:
            objectives: List of objectives to optimize:
                - 'extraction_rate': Maximize Li extraction
                - 'selectivity': Maximize Li/Co selectivity
                - 'cost': Minimize estimated cost
            n_trials: Number of optimization trials
            
        Returns:
            list: Pareto-optimal solutions
        """
        if objectives is None:
            objectives = ["extraction_rate", "selectivity"]
        
        def objective(trial):
            hbd_name = trial.choice("hbd", list(self.hbds.keys()))
            hba_name = trial.choice("hba", list(self.hbas.keys()))
            
            hbd_smiles = self.hbds[hbd_name]["smiles"]
            hba_smiles = self.hbas[hba_name]["smiles"]
            
            molar_ratio = trial.suggest_float("molar_ratio", 0.5, 3.0)
            water_content = trial.suggest_float("water_content", 0, 30)
            temperature = trial.suggest_float("temperature", 25, 90)
            time_hours = trial.suggest_float("time_hours", 0.5, 24)
            sl_ratio = trial.suggest_float("sl_ratio", 0.01, 0.1)
            
            des_features = {
                "hbd_smiles": hbd_smiles,
                "hba_smiles": hba_smiles,
                "molar_ratio": molar_ratio,
                "water_content": water_content,
            }
            exp_conditions = {
                "temperature": temperature,
                "time_hours": time_hours,
                "solid_liquid_ratio": sl_ratio,
                "stirring_speed": 200,
                "particle_size": 100,
            }
            
            try:
                li_rate = self.model.predict(des_features, exp_conditions)
                sel_result = self.model.predict_selectivity(des_features, exp_conditions)
                sel = sel_result["li_selectivity_over_co"]
            except Exception:
                return -1000, -1000
            
            # Calculate objectives
            values = []
            for obj in objectives:
                if obj == "extraction_rate":
                    values.append(li_rate)
                elif obj == "selectivity":
                    values.append(sel)
                elif obj == "cost":
                    # Simple cost estimate based on chemical complexity
                    cost = self._estimate_cost(hbd_name, hba_name, molar_ratio)
                    values.append(-cost)  # Minimize cost = maximize negative cost
            
            return tuple(values)
        
        n_objectives = len(objectives)
        directions = ["maximize"] * n_objectives
        
        study = optuna.create_study(
            directions=directions,
            sampler=optuna.samplers.NSGAIISampler(seed=42)
        )
        
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        
        # Extract Pareto front
        self.pareto_front = []
        for trial in study.best_trials:
            result = {
                "hbd_name": trial.params.get("hbd"),
                "hba_name": trial.params.get("hba"),
                "molar_ratio": trial.params.get("molar_ratio"),
                "water_content": trial.params.get("water_content"),
                "temperature": trial.params.get("temperature"),
                "time_hours": trial.params.get("time_hours"),
                "sl_ratio": trial.params.get("sl_ratio"),
                "objectives": dict(zip(objectives, trial.values)),
            }
            self.pareto_front.append(result)
        
        logger.info(f"Pareto optimization complete. Found {len(self.pareto_front)} Pareto-optimal solutions")
        
        return self.pareto_front
    
    def _estimate_cost(self, hbd_name: str, hba_name: str, molar_ratio: float) -> float:
        """
        Estimate relative cost of DES formulation.
        
        Simple cost model based on chemical complexity and molar ratio.
        Actual costs should be obtained from chemical suppliers.
        
        Args:
            hbd_name: HBD chemical name
            hba_name: HBA chemical name
            molar_ratio: HBD:HBA molar ratio
            
        Returns:
            float: Relative cost estimate
        """
        # Base costs (relative units, approximate)
        base_costs = {
            "citric_acid": 1.0,
            "malic_acid": 1.2,
            "oxalic_acid": 0.8,
            "lactic_acid": 1.5,
            "ethylene_glycol": 0.5,
            "glycerol": 0.4,
            "urea": 0.3,
            "tartaric_acid": 1.3,
            "succinic_acid": 1.1,
            "levulinic_acid": 1.8,
            "choline_chloride": 1.0,
            "betaine": 1.5,
            "tetramethylammonium_chloride": 2.0,
            "tetrabutylammonium_bromide": 3.0,
            "proline": 2.5,
            "glycine": 0.8,
        }
        
        hbd_cost = base_costs.get(hbd_name, 1.5)
        hba_cost = base_costs.get(hba_name, 1.5)
        
        return hbd_cost * molar_ratio + hba_cost
    
    def get_optimal_conditions(self) -> Optional[Dict[str, Any]]:
        """
        Return the best found conditions from optimization.
        
        Returns:
            dict: Best conditions or None if no optimization has been run
        """
        return self.best_result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # This would require a trained model and database
    print("DESOptimizer module loaded successfully.")
    print("Use with a trained DESExtractionModel and DESDatabase.")
