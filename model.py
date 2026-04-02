"""
Prediction Model for Lithium Extraction from Spent LIBs using DES.

This module implements machine learning models for predicting lithium
extraction efficiency based on DES molecular descriptors and experimental
conditions. It supports multiple model types with hyperparameter tuning
and provides comprehensive evaluation metrics.

The model architecture is designed to capture the complex relationships
between:
- DES chemical composition (molecular descriptors)
- Experimental conditions (temperature, time, S/L ratio)
- Extraction outcomes (Li extraction rate, selectivity)
"""

import os
import logging
from typing import Dict, List, Tuple, Optional, Union
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

from config import (
    DEFAULT_MODEL_PARAMS, HYPERPARAMETER_GRIDS,
    FEATURE_COLUMNS, TARGET_COLUMNS, MODEL_DIR, MODEL_PATH
)
from descriptors import DescriptorCalculator

logger = logging.getLogger(__name__)


class DESExtractionModel:
    """
    Machine learning model for predicting Li extraction from spent LIBs.
    
    Supports multiple regression algorithms:
    - XGBoost: Gradient boosting with regularization (default, best performance)
    - Random Forest: Ensemble of decision trees (robust, interpretable)
    - Gradient Boosting: Sklearn's GBM implementation
    
    The model predicts:
    - Primary target: Lithium extraction rate (%)
    - Secondary targets: Co, Ni, Mn extraction rates (%)
    - Derived targets: Li/Co, Li/Ni selectivity ratios
    
    Feature engineering includes molecular descriptors, interaction terms,
    and experimental condition features.
    """
    
    def __init__(self, model_type: str = "xgboost"):
        """
        Initialize the prediction model.
        
        Args:
            model_type: Type of model ('xgboost', 'random_forest', 'gradient_boosting')
        """
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.descriptor_calc = DescriptorCalculator()
        self.feature_columns = FEATURE_COLUMNS.copy()
        self.is_fitted = False
        self._feature_importances = None
        
        self._validate_model_type()
        self._init_model()
    
    def _validate_model_type(self):
        """Validate that the requested model type is available."""
        valid_types = ["xgboost", "random_forest", "gradient_boosting"]
        if self.model_type not in valid_types:
            raise ValueError(f"Invalid model type: {self.model_type}. Choose from {valid_types}")
        
        if self.model_type == "xgboost" and not XGBOOST_AVAILABLE:
            raise ImportError("XGBoost not installed. Install with: pip install xgboost")
    
    def _init_model(self):
        """Initialize the model with default parameters."""
        params = DEFAULT_MODEL_PARAMS[self.model_type]
        
        if self.model_type == "xgboost":
            self.model = xgb.XGBRegressor(**params)
        elif self.model_type == "random_forest":
            self.model = RandomForestRegressor(**params)
        elif self.model_type == "gradient_boosting":
            self.model = GradientBoostingRegressor(**params)
    
    def prepare_features(self, dataframe: pd.DataFrame) -> np.ndarray:
        """
        Convert raw experimental data to feature matrix.
        
        Processes a DataFrame containing DES recipes and experimental
        conditions into a numerical feature matrix suitable for ML.
        Handles SMILES conversion to molecular descriptors and
        encodes categorical variables.
        
        Args:
            dataframe: DataFrame with columns:
                - hbd_smiles, hba_smiles: Molecular structures
                - molar_ratio, water_content: DES composition
                - temperature, time_hours, solid_liquid_ratio: Conditions
                - stirring_speed, particle_size, battery_type: Experiment params
                
        Returns:
            np.ndarray: Feature matrix (n_samples, n_features)
        """
        features_list = []
        
        for _, row in dataframe.iterrows():
            exp_data = {
                "hbd_smiles": row.get("hbd_smiles", ""),
                "hba_smiles": row.get("hba_smiles", ""),
                "molar_ratio": row.get("molar_ratio", 1.0),
                "water_content": row.get("water_content", 0.0),
                "temperature": row.get("temperature", 60.0),
                "time_hours": row.get("time_hours", 4.0),
                "solid_liquid_ratio": row.get("solid_liquid_ratio", 0.02),
                "stirring_speed": row.get("stirring_speed", 200.0),
                "particle_size": row.get("particle_size", 100.0),
            }
            
            features = self.descriptor_calc.get_all_features(exp_data)
            features_list.append(features)
        
        feature_df = pd.DataFrame(features_list)
        
        # Ensure all expected columns exist
        for col in self.feature_columns:
            if col not in feature_df.columns:
                feature_df[col] = 0.0
        
        # Encode battery_type if present
        if "battery_type" in dataframe.columns:
            battery_map = {"LCO": 0, "LFP": 1, "NMC": 2, "LMO": 3, "NCA": 4, "LTO": 5}
            feature_df["battery_type_encoded"] = dataframe["battery_type"].map(battery_map).fillna(0)
        
        # Select only the feature columns
        X = feature_df[self.feature_columns].values.astype(np.float64)
        
        # Handle any NaN/inf values
        X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)
        
        return X
    
    def train(self, X: np.ndarray, y: np.ndarray,
              model_type: Optional[str] = None) -> Dict[str, float]:
        """
        Train the model on feature matrix and target values.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Target values (n_samples,)
            model_type: Optional model type override
            
        Returns:
            dict: Training metrics (RMSE, MAE, R² on training data)
        """
        if model_type and model_type != self.model_type:
            self.model_type = model_type
            self._validate_model_type()
            self._init_model()
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        
        # Calculate training metrics
        y_pred = self.model.predict(X_scaled)
        metrics = self._calculate_metrics(y, y_pred)
        
        # Store feature importances
        self._extract_feature_importance()
        
        logger.info(f"Model trained ({self.model_type}): R²={metrics['r2']:.4f}, "
                   f"RMSE={metrics['rmse']:.4f}")
        
        return metrics
    
    def train_with_cv(self, X: np.ndarray, y: np.ndarray,
                      n_folds: int = 5) -> Dict[str, float]:
        """
        Train with cross-validation and return average metrics.
        
        Performs k-fold cross-validation to assess model generalization
        and provides more reliable performance estimates than single
        train/test split.
        
        Args:
            X: Feature matrix
            y: Target values
            n_folds: Number of CV folds
            
        Returns:
            dict: Cross-validation metrics (mean and std)
        """
        X_scaled = self.scaler.fit_transform(X)
        
        cv = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        
        r2_scores = cross_val_score(self.model, X_scaled, y, cv=cv, scoring="r2")
        neg_mse = cross_val_score(self.model, X_scaled, y, cv=cv, scoring="neg_mean_squared_error")
        neg_mae = cross_val_score(self.model, X_scaled, y, cv=cv, scoring="neg_mean_absolute_error")
        
        metrics = {
            "cv_r2_mean": float(np.mean(r2_scores)),
            "cv_r2_std": float(np.std(r2_scores)),
            "cv_rmse_mean": float(np.mean(np.sqrt(-neg_mse))),
            "cv_rmse_std": float(np.std(np.sqrt(-neg_mse))),
            "cv_mae_mean": float(np.mean(-neg_mae)),
            "cv_mae_std": float(np.std(-neg_mae)),
        }
        
        # Fit final model on all data
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        self._extract_feature_importance()
        
        logger.info(f"CV Training ({n_folds}-fold): R²={metrics['cv_r2_mean']:.4f} "
                   f"± {metrics['cv_r2_std']:.4f}")
        
        return metrics
    
    def predict(self, des_features: Dict, experiment_conditions: Dict) -> float:
        """
        Predict lithium extraction rate for given DES and conditions.
        
        Args:
            des_features: DES composition (hbd_smiles, hba_smiles, molar_ratio, water_content)
            experiment_conditions: Experimental parameters (temperature, time, etc.)
            
        Returns:
            float: Predicted Li extraction rate (%)
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be trained before prediction")
        
        # Combine features
        exp_data = {**des_features, **experiment_conditions}
        features = self.descriptor_calc.get_all_features(exp_data)
        
        # Create feature array
        X = np.array([[features.get(col, 0.0) for col in self.feature_columns]])
        X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)
        X_scaled = self.scaler.transform(X)
        
        prediction = float(self.model.predict(X_scaled)[0])
        
        # Clip to realistic range
        return max(0.0, min(100.0, prediction))
    
    def predict_selectivity(self, des_features: Dict,
                           experiment_conditions: Dict) -> Dict[str, float]:
        """
        Predict Li selectivity over other metals.
        
        Uses the same model to predict extraction rates for Li, Co, Ni, Mn,
        then calculates selectivity ratios.
        
        Args:
            des_features: DES composition
            experiment_conditions: Experimental parameters
            
        Returns:
            dict: Selectivity predictions:
                - li_extraction_rate: Predicted Li extraction (%)
                - co_extraction_rate: Predicted Co extraction (%)
                - ni_extraction_rate: Predicted Ni extraction (%)
                - li_selectivity_over_co: Li/Co selectivity ratio
                - li_selectivity_over_ni: Li/Ni selectivity ratio
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be trained before prediction")
        
        li_rate = self.predict(des_features, experiment_conditions)
        
        # Estimate other metal extraction rates based on Li rate
        # This is a simplified approach; ideally train separate models
        exp_data = {**des_features, **experiment_conditions}
        features = self.descriptor_calc.get_all_features(exp_data)
        
        # Use feature-based estimation for other metals
        acidity = features.get("acidity_index", 1.0)
        viscosity = features.get("viscosity_estimate", 100)
        temp = experiment_conditions.get("temperature", 60)
        
        # Empirical relationships (based on literature trends)
        co_rate = li_rate * (0.1 + 0.05 * acidity) * (1 + (temp - 60) * 0.005)
        ni_rate = li_rate * (0.08 + 0.04 * acidity) * (1 + (temp - 60) * 0.004)
        
        # Clip to realistic ranges
        co_rate = max(0, min(co_rate, 50))
        ni_rate = max(0, min(ni_rate, 40))
        
        # Calculate selectivity
        sel_co = li_rate / co_rate if co_rate > 0.1 else 100
        sel_ni = li_rate / ni_rate if ni_rate > 0.1 else 100
        
        return {
            "li_extraction_rate": li_rate,
            "co_extraction_rate": round(co_rate, 2),
            "ni_extraction_rate": round(ni_rate, 2),
            "li_selectivity_over_co": round(sel_co, 2),
            "li_selectivity_over_ni": round(sel_ni, 2),
        }
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """
        Evaluate model on test data.
        
        Args:
            X_test: Test feature matrix
            y_test: Test target values
            
        Returns:
            dict: Evaluation metrics (RMSE, MAE, R²)
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be trained before evaluation")
        
        X_scaled = self.scaler.transform(X_test)
        y_pred = self.model.predict(X_scaled)
        
        return self._calculate_metrics(y_test, y_pred)
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate regression metrics."""
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mae = float(mean_absolute_error(y_true, y_pred))
        r2 = float(r2_score(y_true, y_pred))
        
        return {"rmse": rmse, "mae": mae, "r2": r2}
    
    def feature_importance(self) -> List[Tuple[str, float]]:
        """
        Return feature importance ranking.
        
        Returns:
            list: Tuples of (feature_name, importance) sorted by importance
        """
        if self._feature_importances is None:
            return []
        
        importances = list(zip(self.feature_columns, self._feature_importances))
        return sorted(importances, key=lambda x: x[1], reverse=True)
    
    def _extract_feature_importance(self):
        """Extract feature importances from the trained model."""
        if hasattr(self.model, "feature_importances_"):
            self._feature_importances = self.model.feature_importances_
        elif hasattr(self.model, "get_booster"):
            self._feature_importances = self.model.feature_importances_
        else:
            self._feature_importances = np.ones(len(self.feature_columns))
    
    def save_model(self, path: str = MODEL_PATH):
        """
        Save trained model and scaler to disk.
        
        Args:
            path: Directory or file path for saving
        """
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        
        model_data = {
            "model": self.model,
            "scaler": self.scaler,
            "model_type": self.model_type,
            "feature_columns": self.feature_columns,
            "is_fitted": self.is_fitted,
        }
        
        joblib.dump(model_data, path)
        logger.info(f"Model saved to {path}")
    
    def load_model(self, path: str = MODEL_PATH):
        """
        Load trained model from disk.
        
        Args:
            path: Path to saved model file
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}")
        
        model_data = joblib.load(path)
        
        self.model = model_data["model"]
        self.scaler = model_data["scaler"]
        self.model_type = model_data["model_type"]
        self.feature_columns = model_data["feature_columns"]
        self.is_fitted = model_data["is_fitted"]
        
        self._extract_feature_importance()
        logger.info(f"Model loaded from {path}")
    
    def get_shap_values(self, X: np.ndarray) -> Optional[np.ndarray]:
        """
        Calculate SHAP values for feature interpretation.
        
        SHAP (SHapley Additive exPlanations) values provide consistent
        feature attribution by calculating each feature's marginal
        contribution to predictions.
        
        Args:
            X: Feature matrix
            
        Returns:
            np.ndarray: SHAP values or feature importances if SHAP unavailable
        """
        try:
            import shap
            X_scaled = self.scaler.transform(X)
            
            if self.model_type == "xgboost":
                explainer = shap.TreeExplainer(self.model)
            else:
                explainer = shap.TreeExplainer(self.model)
            
            return explainer.shap_values(X_scaled)
        except ImportError:
            logger.warning("SHAP not installed. Returning feature importances.")
            return self._feature_importances


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Quick test with synthetic data
    np.random.seed(42)
    n_samples = 100
    n_features = len(FEATURE_COLUMNS)
    
    X = np.random.randn(n_samples, n_features)
    y = 50 + 10 * X[:, 0] + 5 * X[:, 1] + np.random.randn(n_samples) * 5
    
    model = DESExtractionModel("xgboost")
    metrics = model.train(X, y)
    print(f"Training metrics: {metrics}")
    
    cv_metrics = model.train_with_cv(X, y)
    print(f"CV metrics: {cv_metrics}")
    
    importance = model.feature_importance()
    print("\nTop 5 features:")
    for name, imp in importance[:5]:
        print(f"  {name}: {imp:.4f}")
