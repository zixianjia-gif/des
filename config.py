"""
Configuration file for DES Lithium Extraction Prediction System.

Contains database paths, model parameters, feature definitions,
common DES components, and default experimental conditions.
"""

import os

# Base directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Database configuration
DATABASE_PATH = os.path.join(BASE_DIR, "des_lithium_extraction.db")

# Model configuration
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "extraction_model.joblib")
SELECTIVITY_MODEL_PATH = os.path.join(MODEL_DIR, "selectivity_model.joblib")

# Default model parameters
DEFAULT_MODEL_PARAMS = {
    "xgboost": {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "random_state": 42,
    },
    "random_forest": {
        "n_estimators": 300,
        "max_depth": 10,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "random_state": 42,
    },
    "gradient_boosting": {
        "n_estimators": 300,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "random_state": 42,
    },
}

# Hyperparameter tuning grids
HYPERPARAMETER_GRIDS = {
    "xgboost": {
        "n_estimators": [100, 200, 300, 500],
        "max_depth": [3, 5, 7, 9],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "subsample": [0.6, 0.7, 0.8, 0.9],
        "colsample_bytree": [0.6, 0.7, 0.8, 0.9],
        "reg_alpha": [0, 0.01, 0.1, 1.0],
        "reg_lambda": [0.1, 0.5, 1.0, 2.0],
    },
    "random_forest": {
        "n_estimators": [100, 200, 300, 500],
        "max_depth": [5, 10, 15, 20, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    },
    "gradient_boosting": {
        "n_estimators": [100, 200, 300, 500],
        "max_depth": [3, 5, 7, 9],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "subsample": [0.6, 0.7, 0.8, 0.9],
    },
}

# Feature definitions
FEATURE_COLUMNS = [
    # HBD molecular descriptors
    "hbd_mw", "hbd_logp", "hbd_hbd_count", "hbd_hba_count",
    "hbd_tpsa", "hbd_rot_bonds", "hbd_ring_count", "hbd_pka",
    # HBA molecular descriptors
    "hba_mw", "hba_logp", "hba_hbd_count", "hba_hba_count",
    "hba_tpsa", "hba_rot_bonds", "hba_ring_count", "hba_pka",
    # System properties
    "molar_ratio", "water_content",
    # Interaction features
    "mw_diff", "logp_diff", "tpsa_diff", "pka_diff",
    "hbd_hba_compatibility", "acid_base_strength",
    # Hydrogen bonding
    "h_bond_donor_strength", "h_bond_acceptor_strength",
    "h_bond_capacity_total",
    # Viscosity estimate
    "viscosity_estimate",
    # Experimental conditions
    "temperature", "time_hours", "solid_liquid_ratio",
    "stirring_speed", "particle_size",
    # Derived features
    "temp_time_interaction", "sl_ratio_time",
    "acidity_viscosity_ratio",
]

TARGET_COLUMNS = [
    "li_extraction_rate",
    "co_extraction_rate",
    "ni_extraction_rate",
    "mn_extraction_rate",
    "li_selectivity_over_co",
    "li_selectivity_over_ni",
    "purity",
]

# Common HBDs (Hydrogen Bond Donors) with SMILES
COMMON_HBDS = {
    "citric_acid": {
        "smiles": "C(C(=O)O)(C(C(=O)O)O)O",
        "name": "Citric Acid",
        "mw": 192.12,
        "pka": [3.13, 4.76, 6.40],
        "functional_groups": ["carboxylic_acid", "hydroxyl"],
    },
    "malic_acid": {
        "smiles": "C(C(C(=O)O)O)C(=O)O",
        "name": "Malic Acid",
        "mw": 134.09,
        "pka": [3.40, 5.11],
        "functional_groups": ["carboxylic_acid", "hydroxyl"],
    },
    "oxalic_acid": {
        "smiles": "C(=O)(C(=O)O)O",
        "name": "Oxalic Acid",
        "mw": 90.03,
        "pka": [1.25, 4.14],
        "functional_groups": ["carboxylic_acid"],
    },
    "lactic_acid": {
        "smiles": "CC(C(=O)O)O",
        "name": "Lactic Acid",
        "mw": 90.08,
        "pka": [3.86],
        "functional_groups": ["carboxylic_acid", "hydroxyl"],
    },
    "ethylene_glycol": {
        "smiles": "C(CO)O",
        "name": "Ethylene Glycol",
        "mw": 62.07,
        "pka": [14.2],
        "functional_groups": ["hydroxyl"],
    },
    "glycerol": {
        "smiles": "C(C(CO)O)O",
        "name": "Glycerol",
        "mw": 92.09,
        "pka": [14.4],
        "functional_groups": ["hydroxyl"],
    },
    "urea": {
        "smiles": "C(=O)(N)N",
        "name": "Urea",
        "mw": 60.06,
        "pka": [0.18],
        "functional_groups": ["amide"],
    },
    "tartaric_acid": {
        "smiles": "C(C(C(=O)O)O)(C(=O)O)O",
        "name": "Tartaric Acid",
        "mw": 150.09,
        "pka": [2.98, 4.34],
        "functional_groups": ["carboxylic_acid", "hydroxyl"],
    },
    "succinic_acid": {
        "smiles": "C(CC(=O)O)C(=O)O",
        "name": "Succinic Acid",
        "mw": 118.09,
        "pka": [4.21, 5.64],
        "functional_groups": ["carboxylic_acid"],
    },
    "levulinic_acid": {
        "smiles": "CC(=O)CCC(=O)O",
        "name": "Levulinic Acid",
        "mw": 116.12,
        "pka": [4.6],
        "functional_groups": ["carboxylic_acid", "ketone"],
    },
}

# Common HBAs (Hydrogen Bond Acceptors) with SMILES
COMMON_HBAS = {
    "choline_chloride": {
        "smiles": "C[N+](C)(C)CCO.[Cl-]",
        "name": "Choline Chloride",
        "mw": 139.62,
        "pka": None,
        "functional_groups": ["quaternary_ammonium", "hydroxyl"],
    },
    "betaine": {
        "smiles": "C[N+](C)(C)CC(=O)[O-]",
        "name": "Betaine",
        "mw": 117.15,
        "pka": None,
        "functional_groups": ["quaternary_ammonium", "carboxylate"],
    },
    "tetramethylammonium_chloride": {
        "smiles": "C[N+](C)(C)C.[Cl-]",
        "name": "Tetramethylammonium Chloride",
        "mw": 109.60,
        "pka": None,
        "functional_groups": ["quaternary_ammonium"],
    },
    "tetrabutylammonium_bromide": {
        "smiles": "CCCC[N+](CCCC)(CCCC)CCCC.[Br-]",
        "name": "Tetrabutylammonium Bromide",
        "mw": 322.37,
        "pka": None,
        "functional_groups": ["quaternary_ammonium"],
    },
    "proline": {
        "smiles": "C1CC(NC1)C(=O)O",
        "name": "L-Proline",
        "mw": 115.13,
        "pka": [1.99, 10.60],
        "functional_groups": ["amine", "carboxylic_acid"],
    },
    "glycine": {
        "smiles": "NCC(=O)O",
        "name": "Glycine",
        "mw": 75.07,
        "pka": [2.34, 9.60],
        "functional_groups": ["amine", "carboxylic_acid"],
    },
}

# Default experiment conditions
DEFAULT_EXPERIMENT_CONDITIONS = {
    "temperature": 60.0,  # degrees Celsius
    "time_hours": 4.0,  # hours
    "solid_liquid_ratio": 0.02,  # g/mL (1:50 ratio)
    "stirring_speed": 200,  # rpm
    "particle_size": 100,  # mesh
    "battery_type": "LCO",  # Lithium Cobalt Oxide
}

# Battery types
BATTERY_TYPES = ["LCO", "LFP", "NMC", "LMO", "NCA", "LTO"]

# Optimization constraints
DEFAULT_OPTIMIZATION_CONSTRAINTS = {
    "max_viscosity": 500,  # cP
    "min_selectivity": 5.0,
    "temperature_range": (25, 90),
    "time_range": (0.5, 24),
    "sl_ratio_range": (0.01, 0.1),
    "water_content_range": (0, 30),
}

# Logging configuration
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_FILE = os.path.join(BASE_DIR, "des_extraction.log")
