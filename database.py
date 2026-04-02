"""
SQLite Database Manager for Deep Eutectic Solvent (DES) Experimental Data.

This module provides a comprehensive database system for storing and querying
DES recipes, experimental conditions, and lithium extraction results from
spent lithium-ion batteries. The database schema is designed to support
machine learning workflows for predicting extraction efficiency.

The three-table structure (des_recipes, experiments, results) allows for
flexible experimental design where multiple experiments can be run with
the same DES formulation under different conditions.
"""

import sqlite3
import logging
from datetime import datetime
from typing import Optional, List, Dict, Tuple, Any
import pandas as pd

from config import DATABASE_PATH

logger = logging.getLogger(__name__)


class DESDatabase:
    """
    SQLite database manager for DES experimental data.
    
    Manages three interconnected tables:
    - des_recipes: Chemical composition of deep eutectic solvents
    - experiments: Experimental conditions for each extraction run
    - results: Extraction rates and selectivity measurements
    
    The relational design allows tracking multiple experiments per DES recipe
    and multiple results per experiment (e.g., replicate measurements).
    """
    
    def __init__(self, db_path: str = DATABASE_PATH):
        """
        Initialize database connection.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self.conn = None
        self._connect()
        self.create_tables()
    
    def _connect(self):
        """Establish database connection with foreign key support."""
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.row_factory = sqlite3.Row
        logger.info(f"Connected to database: {self.db_path}")
    
    def create_tables(self):
        """
        Create database tables if they don't exist.
        
        Creates three tables with appropriate foreign key relationships:
        - des_recipes: Stores DES chemical composition
        - experiments: Stores experimental conditions linked to DES recipes
        - results: Stores extraction outcomes linked to experiments
        """
        cursor = self.conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS des_recipes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                hbd_name TEXT NOT NULL,
                hbd_smiles TEXT NOT NULL,
                hba_name TEXT NOT NULL,
                hba_smiles TEXT NOT NULL,
                molar_ratio REAL NOT NULL,
                water_content REAL DEFAULT 0.0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                des_id INTEGER NOT NULL,
                temperature REAL NOT NULL,
                time_hours REAL NOT NULL,
                solid_liquid_ratio REAL NOT NULL,
                stirring_speed REAL DEFAULT 200.0,
                particle_size REAL DEFAULT 100.0,
                battery_type TEXT DEFAULT 'LCO',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (des_id) REFERENCES des_recipes(id)
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id INTEGER NOT NULL,
                li_extraction_rate REAL NOT NULL,
                co_extraction_rate REAL DEFAULT 0.0,
                ni_extraction_rate REAL DEFAULT 0.0,
                mn_extraction_rate REAL DEFAULT 0.0,
                li_selectivity_over_co REAL DEFAULT 0.0,
                li_selectivity_over_ni REAL DEFAULT 0.0,
                purity REAL DEFAULT 0.0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (experiment_id) REFERENCES experiments(id)
            )
        """)
        
        self.conn.commit()
        logger.info("Database tables created/verified successfully")
    
    def insert_des(self, hbd_name: str, hbd_smiles: str, hba_name: str,
                   hba_smiles: str, molar_ratio: float,
                   water_content: float = 0.0) -> int:
        """
        Insert a new DES recipe into the database.
        
        Args:
            hbd_name: Name of hydrogen bond donor
            hbd_smiles: SMILES string of HBD
            hba_name: Name of hydrogen bond acceptor
            hba_smiles: SMILES string of HBA
            molar_ratio: Molar ratio of HBD to HBA
            water_content: Water content percentage (0-100)
            
        Returns:
            int: ID of the inserted DES recipe
        """
        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT INTO des_recipes (hbd_name, hbd_smiles, hba_name, hba_smiles, 
                                    molar_ratio, water_content)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (hbd_name, hbd_smiles, hba_name, hba_smiles, molar_ratio, water_content))
        self.conn.commit()
        des_id = cursor.lastrowid
        logger.info(f"Inserted DES recipe: {hbd_name} + {hba_name} (ID: {des_id})")
        return des_id
    
    def insert_experiment(self, des_id: int, temperature: float, time_hours: float,
                         solid_liquid_ratio: float, stirring_speed: float = 200.0,
                         particle_size: float = 100.0,
                         battery_type: str = "LCO") -> int:
        """
        Insert a new experiment record.
        
        Args:
            des_id: Foreign key to des_recipes table
            temperature: Extraction temperature in Celsius
            time_hours: Extraction time in hours
            solid_liquid_ratio: Solid to liquid ratio (g/mL)
            stirring_speed: Stirring speed in rpm
            particle_size: Battery particle size in mesh
            battery_type: Type of lithium-ion battery cathode
            
        Returns:
            int: ID of the inserted experiment
        """
        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT INTO experiments (des_id, temperature, time_hours, 
                                    solid_liquid_ratio, stirring_speed,
                                    particle_size, battery_type)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (des_id, temperature, time_hours, solid_liquid_ratio,
              stirring_speed, particle_size, battery_type))
        self.conn.commit()
        exp_id = cursor.lastrowid
        logger.info(f"Inserted experiment (ID: {exp_id}) for DES {des_id}")
        return exp_id
    
    def insert_result(self, experiment_id: int, li_extraction_rate: float,
                     co_extraction_rate: float = 0.0,
                     ni_extraction_rate: float = 0.0,
                     mn_extraction_rate: float = 0.0,
                     li_selectivity_over_co: float = 0.0,
                     li_selectivity_over_ni: float = 0.0,
                     purity: float = 0.0) -> int:
        """
        Insert extraction results for an experiment.
        
        Args:
            experiment_id: Foreign key to experiments table
            li_extraction_rate: Lithium extraction percentage (0-100)
            co_extraction_rate: Cobalt extraction percentage (0-100)
            ni_extraction_rate: Nickel extraction percentage (0-100)
            mn_extraction_rate: Manganese extraction percentage (0-100)
            li_selectivity_over_co: Li/Co selectivity ratio
            li_selectivity_over_ni: Li/Ni selectivity ratio
            purity: Lithium product purity percentage
            
        Returns:
            int: ID of the inserted result
        """
        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT INTO results (experiment_id, li_extraction_rate, 
                                co_extraction_rate, ni_extraction_rate,
                                mn_extraction_rate, li_selectivity_over_co,
                                li_selectivity_over_ni, purity)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (experiment_id, li_extraction_rate, co_extraction_rate,
              ni_extraction_rate, mn_extraction_rate, li_selectivity_over_co,
              li_selectivity_over_ni, purity))
        self.conn.commit()
        result_id = cursor.lastrowid
        logger.info(f"Inserted result (ID: {result_id}) for experiment {experiment_id}")
        return result_id
    
    def query_by_hbd(self, hbd_name: str) -> pd.DataFrame:
        """
        Query all experiments using a specific HBD.
        
        Args:
            hbd_name: Name of the hydrogen bond donor
            
        Returns:
            pd.DataFrame: Combined data from all three tables
        """
        query = """
            SELECT dr.*, e.*, r.*
            FROM des_recipes dr
            JOIN experiments e ON dr.id = e.des_id
            JOIN results r ON e.id = r.experiment_id
            WHERE dr.hbd_name = ?
        """
        return pd.read_sql_query(query, self.conn, params=(hbd_name,))
    
    def query_by_hba(self, hba_name: str) -> pd.DataFrame:
        """
        Query all experiments using a specific HBA.
        
        Args:
            hba_name: Name of the hydrogen bond acceptor
            
        Returns:
            pd.DataFrame: Combined data from all three tables
        """
        query = """
            SELECT dr.*, e.*, r.*
            FROM des_recipes dr
            JOIN experiments e ON dr.id = e.des_id
            JOIN results r ON e.id = r.experiment_id
            WHERE dr.hba_name = ?
        """
        return pd.read_sql_query(query, self.conn, params=(hba_name,))
    
    def query_by_extraction_rate(self, min_rate: float = 0.0,
                                 max_rate: float = 100.0) -> pd.DataFrame:
        """
        Query experiments within a lithium extraction rate range.
        
        Args:
            min_rate: Minimum Li extraction rate (%)
            max_rate: Maximum Li extraction rate (%)
            
        Returns:
            pd.DataFrame: Experiments within the specified range
        """
        query = """
            SELECT dr.*, e.*, r.*
            FROM des_recipes dr
            JOIN experiments e ON dr.id = e.des_id
            JOIN results r ON e.id = r.experiment_id
            WHERE r.li_extraction_rate BETWEEN ? AND ?
            ORDER BY r.li_extraction_rate DESC
        """
        return pd.read_sql_query(query, self.conn, params=(min_rate, max_rate))
    
    def export_to_dataframe(self) -> pd.DataFrame:
        """
        Export all data as a single joined DataFrame.
        
        Returns:
            pd.DataFrame: Complete dataset with DES recipes, experiments, and results
        """
        query = """
            SELECT dr.id as des_id, dr.hbd_name, dr.hbd_smiles, 
                   dr.hba_name, dr.hba_smiles, dr.molar_ratio, dr.water_content,
                   e.id as experiment_id, e.temperature, e.time_hours,
                   e.solid_liquid_ratio, e.stirring_speed, e.particle_size,
                   e.battery_type,
                   r.id as result_id, r.li_extraction_rate, r.co_extraction_rate,
                   r.ni_extraction_rate, r.mn_extraction_rate,
                   r.li_selectivity_over_co, r.li_selectivity_over_ni, r.purity
            FROM des_recipes dr
            JOIN experiments e ON dr.id = e.des_id
            JOIN results r ON e.id = r.experiment_id
        """
        return pd.read_sql_query(query, self.conn)
    
    def get_all_des_recipes(self) -> pd.DataFrame:
        """
        Get all DES recipes.
        
        Returns:
            pd.DataFrame: All DES recipes
        """
        return pd.read_sql_query("SELECT * FROM des_recipes", self.conn)
    
    def get_des_by_id(self, des_id: int) -> Optional[Dict]:
        """
        Get a specific DES recipe by ID.
        
        Args:
            des_id: DES recipe ID
            
        Returns:
            dict: DES recipe data or None if not found
        """
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM des_recipes WHERE id = ?", (des_id,))
        row = cursor.fetchone()
        if row:
            return dict(row)
        return None
    
    def close(self):
        """Close database connection."""
        if self.conn:
            self.conn.close()
            logger.info("Database connection closed")
    
    def __del__(self):
        """Ensure database connection is closed on deletion."""
        try:
            self.close()
        except:
            pass
    
    def insert_sample_data(self):
        """
        Insert realistic sample data for lithium extraction from spent LIBs.
        
        Includes 25+ DES recipes based on literature values for lithium extraction
        from various cathode materials (LCO, NMC, LFP). Extraction rates reflect
        typical experimental results reported in the literature.
        
        Key trends in the sample data:
        - Citric acid-based DES show high Li extraction (70-95%)
        - Oxalic acid provides good selectivity but moderate extraction
        - Higher temperatures generally improve extraction rates
        - Longer extraction times increase extraction up to equilibrium
        """
        logger.info("Inserting sample DES data...")
        
        # Define realistic DES recipes with experimental conditions and results
        # Based on literature data for Li extraction from spent LIBs
        sample_data = [
            # Citric acid + Choline chloride systems (high extraction efficiency)
            {
                "hbd_name": "citric_acid", "hbd_smiles": "C(C(=O)O)(C(C(=O)O)O)O",
                "hba_name": "choline_chloride", "hba_smiles": "C[N+](C)(C)CCO.[Cl-]",
                "molar_ratio": 1.0, "water_content": 5.0,
                "temperature": 80.0, "time_hours": 4.0, "sl_ratio": 0.02,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "LCO",
                "li_ext": 92.5, "co_ext": 15.2, "ni_ext": 8.5, "mn_ext": 12.1,
                "sel_co": 6.08, "sel_ni": 10.88, "purity": 95.2
            },
            {
                "hbd_name": "citric_acid", "hbd_smiles": "C(C(=O)O)(C(C(=O)O)O)O",
                "hba_name": "choline_chloride", "hba_smiles": "C[N+](C)(C)CCO.[Cl-]",
                "molar_ratio": 1.0, "water_content": 5.0,
                "temperature": 60.0, "time_hours": 4.0, "sl_ratio": 0.02,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "LCO",
                "li_ext": 85.3, "co_ext": 12.1, "ni_ext": 7.2, "mn_ext": 10.5,
                "sel_co": 7.05, "sel_ni": 11.85, "purity": 96.1
            },
            {
                "hbd_name": "citric_acid", "hbd_smiles": "C(C(=O)O)(C(C(=O)O)O)O",
                "hba_name": "choline_chloride", "hba_smiles": "C[N+](C)(C)CCO.[Cl-]",
                "molar_ratio": 2.0, "water_content": 5.0,
                "temperature": 80.0, "time_hours": 6.0, "sl_ratio": 0.02,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "LCO",
                "li_ext": 94.8, "co_ext": 18.5, "ni_ext": 10.2, "mn_ext": 15.3,
                "sel_co": 5.12, "sel_ni": 9.29, "purity": 93.8
            },
            {
                "hbd_name": "citric_acid", "hbd_smiles": "C(C(=O)O)(C(C(=O)O)O)O",
                "hba_name": "choline_chloride", "hba_smiles": "C[N+](C)(C)CCO.[Cl-]",
                "molar_ratio": 1.0, "water_content": 10.0,
                "temperature": 80.0, "time_hours": 4.0, "sl_ratio": 0.02,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "NMC",
                "li_ext": 88.7, "co_ext": 22.3, "ni_ext": 18.5, "mn_ext": 20.1,
                "sel_co": 3.98, "sel_ni": 4.79, "purity": 89.5
            },
            {
                "hbd_name": "citric_acid", "hbd_smiles": "C(C(=O)O)(C(C(=O)O)O)O",
                "hba_name": "choline_chloride", "hba_smiles": "C[N+](C)(C)CCO.[Cl-]",
                "molar_ratio": 1.5, "water_content": 0.0,
                "temperature": 90.0, "time_hours": 8.0, "sl_ratio": 0.01,
                "stirring_speed": 300, "particle_size": 80, "battery_type": "LCO",
                "li_ext": 95.2, "co_ext": 20.1, "ni_ext": 12.5, "mn_ext": 16.8,
                "sel_co": 4.74, "sel_ni": 7.62, "purity": 92.3
            },
            # Malic acid + Choline chloride systems
            {
                "hbd_name": "malic_acid", "hbd_smiles": "C(C(C(=O)O)O)C(=O)O",
                "hba_name": "choline_chloride", "hba_smiles": "C[N+](C)(C)CCO.[Cl-]",
                "molar_ratio": 1.0, "water_content": 5.0,
                "temperature": 80.0, "time_hours": 4.0, "sl_ratio": 0.02,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "LCO",
                "li_ext": 82.1, "co_ext": 10.5, "ni_ext": 6.8, "mn_ext": 9.2,
                "sel_co": 7.82, "sel_ni": 12.07, "purity": 96.8
            },
            {
                "hbd_name": "malic_acid", "hbd_smiles": "C(C(C(=O)O)O)C(=O)O",
                "hba_name": "choline_chloride", "hba_smiles": "C[N+](C)(C)CCO.[Cl-]",
                "molar_ratio": 1.0, "water_content": 5.0,
                "temperature": 60.0, "time_hours": 6.0, "sl_ratio": 0.02,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "LCO",
                "li_ext": 75.4, "co_ext": 8.2, "ni_ext": 5.5, "mn_ext": 7.8,
                "sel_co": 9.20, "sel_ni": 13.71, "purity": 97.5
            },
            {
                "hbd_name": "malic_acid", "hbd_smiles": "C(C(C(=O)O)O)C(=O)O",
                "hba_name": "choline_chloride", "hba_smiles": "C[N+](C)(C)CCO.[Cl-]",
                "molar_ratio": 2.0, "water_content": 5.0,
                "temperature": 80.0, "time_hours": 4.0, "sl_ratio": 0.02,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "LCO",
                "li_ext": 84.5, "co_ext": 12.8, "ni_ext": 8.1, "mn_ext": 11.2,
                "sel_co": 6.60, "sel_ni": 10.43, "purity": 95.9
            },
            # Oxalic acid + Choline chloride (high selectivity, moderate extraction)
            {
                "hbd_name": "oxalic_acid", "hbd_smiles": "C(=O)(C(=O)O)O",
                "hba_name": "choline_chloride", "hba_smiles": "C[N+](C)(C)CCO.[Cl-]",
                "molar_ratio": 1.0, "water_content": 5.0,
                "temperature": 60.0, "time_hours": 4.0, "sl_ratio": 0.02,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "LCO",
                "li_ext": 72.3, "co_ext": 5.2, "ni_ext": 3.8, "mn_ext": 6.1,
                "sel_co": 13.90, "sel_ni": 19.03, "purity": 98.2
            },
            {
                "hbd_name": "oxalic_acid", "hbd_smiles": "C(=O)(C(=O)O)O",
                "hba_name": "choline_chloride", "hba_smiles": "C[N+](C)(C)CCO.[Cl-]",
                "molar_ratio": 1.0, "water_content": 5.0,
                "temperature": 80.0, "time_hours": 4.0, "sl_ratio": 0.02,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "LCO",
                "li_ext": 78.5, "co_ext": 8.5, "ni_ext": 6.2, "mn_ext": 9.8,
                "sel_co": 9.24, "sel_ni": 12.66, "purity": 96.5
            },
            {
                "hbd_name": "oxalic_acid", "hbd_smiles": "C(=O)(C(=O)O)O",
                "hba_name": "choline_chloride", "hba_smiles": "C[N+](C)(C)CCO.[Cl-]",
                "molar_ratio": 0.5, "water_content": 5.0,
                "temperature": 60.0, "time_hours": 6.0, "sl_ratio": 0.02,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "LCO",
                "li_ext": 65.8, "co_ext": 4.1, "ni_ext": 3.2, "mn_ext": 5.5,
                "sel_co": 16.05, "sel_ni": 20.56, "purity": 98.8
            },
            # Lactic acid + Choline chloride
            {
                "hbd_name": "lactic_acid", "hbd_smiles": "CC(C(=O)O)O",
                "hba_name": "choline_chloride", "hba_smiles": "C[N+](C)(C)CCO.[Cl-]",
                "molar_ratio": 1.0, "water_content": 5.0,
                "temperature": 80.0, "time_hours": 4.0, "sl_ratio": 0.02,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "LCO",
                "li_ext": 87.2, "co_ext": 14.5, "ni_ext": 9.2, "mn_ext": 12.8,
                "sel_co": 6.01, "sel_ni": 9.48, "purity": 95.5
            },
            {
                "hbd_name": "lactic_acid", "hbd_smiles": "CC(C(=O)O)O",
                "hba_name": "choline_chloride", "hba_smiles": "C[N+](C)(C)CCO.[Cl-]",
                "molar_ratio": 2.0, "water_content": 5.0,
                "temperature": 80.0, "time_hours": 6.0, "sl_ratio": 0.02,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "LCO",
                "li_ext": 90.5, "co_ext": 18.2, "ni_ext": 11.5, "mn_ext": 15.2,
                "sel_co": 4.97, "sel_ni": 7.87, "purity": 93.8
            },
            {
                "hbd_name": "lactic_acid", "hbd_smiles": "CC(C(=O)O)O",
                "hba_name": "choline_chloride", "hba_smiles": "C[N+](C)(C)CCO.[Cl-]",
                "molar_ratio": 1.0, "water_content": 10.0,
                "temperature": 60.0, "time_hours": 4.0, "sl_ratio": 0.02,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "LCO",
                "li_ext": 78.5, "co_ext": 11.2, "ni_ext": 7.5, "mn_ext": 10.1,
                "sel_co": 7.01, "sel_ni": 10.47, "purity": 96.2
            },
            # Ethylene glycol + Choline chloride
            {
                "hbd_name": "ethylene_glycol", "hbd_smiles": "C(CO)O",
                "hba_name": "choline_chloride", "hba_smiles": "C[N+](C)(C)CCO.[Cl-]",
                "molar_ratio": 2.0, "water_content": 5.0,
                "temperature": 80.0, "time_hours": 4.0, "sl_ratio": 0.02,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "LCO",
                "li_ext": 68.5, "co_ext": 8.2, "ni_ext": 5.5, "mn_ext": 7.8,
                "sel_co": 8.35, "sel_ni": 12.45, "purity": 97.2
            },
            {
                "hbd_name": "ethylene_glycol", "hbd_smiles": "C(CO)O",
                "hba_name": "choline_chloride", "hba_smiles": "C[N+](C)(C)CCO.[Cl-]",
                "molar_ratio": 2.0, "water_content": 5.0,
                "temperature": 60.0, "time_hours": 6.0, "sl_ratio": 0.02,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "LCO",
                "li_ext": 62.3, "co_ext": 6.5, "ni_ext": 4.2, "mn_ext": 6.1,
                "sel_co": 9.58, "sel_ni": 14.83, "purity": 97.8
            },
            # Glycerol + Choline chloride
            {
                "hbd_name": "glycerol", "hbd_smiles": "C(C(CO)O)O",
                "hba_name": "choline_chloride", "hba_smiles": "C[N+](C)(C)CCO.[Cl-]",
                "molar_ratio": 2.0, "water_content": 5.0,
                "temperature": 80.0, "time_hours": 4.0, "sl_ratio": 0.02,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "LCO",
                "li_ext": 65.2, "co_ext": 7.5, "ni_ext": 5.1, "mn_ext": 6.8,
                "sel_co": 8.69, "sel_ni": 12.78, "purity": 97.1
            },
            {
                "hbd_name": "glycerol", "hbd_smiles": "C(C(CO)O)O",
                "hba_name": "choline_chloride", "hba_smiles": "C[N+](C)(C)CCO.[Cl-]",
                "molar_ratio": 1.0, "water_content": 5.0,
                "temperature": 80.0, "time_hours": 6.0, "sl_ratio": 0.02,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "LCO",
                "li_ext": 70.8, "co_ext": 9.8, "ni_ext": 6.5, "mn_ext": 8.5,
                "sel_co": 7.22, "sel_ni": 10.89, "purity": 96.5
            },
            # Urea + Choline chloride
            {
                "hbd_name": "urea", "hbd_smiles": "C(=O)(N)N",
                "hba_name": "choline_chloride", "hba_smiles": "C[N+](C)(C)CCO.[Cl-]",
                "molar_ratio": 2.0, "water_content": 5.0,
                "temperature": 80.0, "time_hours": 4.0, "sl_ratio": 0.02,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "LCO",
                "li_ext": 55.2, "co_ext": 5.8, "ni_ext": 4.2, "mn_ext": 5.5,
                "sel_co": 9.52, "sel_ni": 13.14, "purity": 97.5
            },
            {
                "hbd_name": "urea", "hbd_smiles": "C(=O)(N)N",
                "hba_name": "choline_chloride", "hba_smiles": "C[N+](C)(C)CCO.[Cl-]",
                "molar_ratio": 2.0, "water_content": 5.0,
                "temperature": 60.0, "time_hours": 6.0, "sl_ratio": 0.02,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "LCO",
                "li_ext": 48.5, "co_ext": 4.2, "ni_ext": 3.1, "mn_ext": 4.5,
                "sel_co": 11.55, "sel_ni": 15.65, "purity": 98.1
            },
            # Citric acid + Betaine
            {
                "hbd_name": "citric_acid", "hbd_smiles": "C(C(=O)O)(C(C(=O)O)O)O",
                "hba_name": "betaine", "hba_smiles": "C[N+](C)(C)CC(=O)[O-]",
                "molar_ratio": 1.0, "water_content": 5.0,
                "temperature": 80.0, "time_hours": 4.0, "sl_ratio": 0.02,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "LCO",
                "li_ext": 89.5, "co_ext": 12.8, "ni_ext": 8.2, "mn_ext": 11.5,
                "sel_co": 6.99, "sel_ni": 10.91, "purity": 96.2
            },
            {
                "hbd_name": "citric_acid", "hbd_smiles": "C(C(=O)O)(C(C(=O)O)O)O",
                "hba_name": "betaine", "hba_smiles": "C[N+](C)(C)CC(=O)[O-]",
                "molar_ratio": 2.0, "water_content": 5.0,
                "temperature": 80.0, "time_hours": 6.0, "sl_ratio": 0.02,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "LCO",
                "li_ext": 91.8, "co_ext": 15.5, "ni_ext": 9.8, "mn_ext": 13.8,
                "sel_co": 5.92, "sel_ni": 9.37, "purity": 94.8
            },
            # Malic acid + Betaine
            {
                "hbd_name": "malic_acid", "hbd_smiles": "C(C(C(=O)O)O)C(=O)O",
                "hba_name": "betaine", "hba_smiles": "C[N+](C)(C)CC(=O)[O-]",
                "molar_ratio": 1.0, "water_content": 5.0,
                "temperature": 80.0, "time_hours": 4.0, "sl_ratio": 0.02,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "LCO",
                "li_ext": 79.8, "co_ext": 9.5, "ni_ext": 6.2, "mn_ext": 8.8,
                "sel_co": 8.40, "sel_ni": 12.87, "purity": 96.8
            },
            # Tartaric acid + Choline chloride
            {
                "hbd_name": "tartaric_acid", "hbd_smiles": "C(C(C(=O)O)O)(C(=O)O)O",
                "hba_name": "choline_chloride", "hba_smiles": "C[N+](C)(C)CCO.[Cl-]",
                "molar_ratio": 1.0, "water_content": 5.0,
                "temperature": 80.0, "time_hours": 4.0, "sl_ratio": 0.02,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "LCO",
                "li_ext": 83.5, "co_ext": 11.2, "ni_ext": 7.5, "mn_ext": 10.2,
                "sel_co": 7.46, "sel_ni": 11.13, "purity": 96.5
            },
            {
                "hbd_name": "tartaric_acid", "hbd_smiles": "C(C(C(=O)O)O)(C(=O)O)O",
                "hba_name": "choline_chloride", "hba_smiles": "C[N+](C)(C)CCO.[Cl-]",
                "molar_ratio": 1.0, "water_content": 5.0,
                "temperature": 60.0, "time_hours": 6.0, "sl_ratio": 0.02,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "LCO",
                "li_ext": 76.2, "co_ext": 8.5, "ni_ext": 5.8, "mn_ext": 7.8,
                "sel_co": 8.96, "sel_ni": 13.14, "purity": 97.2
            },
            # Succinic acid + Choline chloride
            {
                "hbd_name": "succinic_acid", "hbd_smiles": "C(CC(=O)O)C(=O)O",
                "hba_name": "choline_chloride", "hba_smiles": "C[N+](C)(C)CCO.[Cl-]",
                "molar_ratio": 1.0, "water_content": 5.0,
                "temperature": 80.0, "time_hours": 4.0, "sl_ratio": 0.02,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "LCO",
                "li_ext": 71.5, "co_ext": 8.8, "ni_ext": 6.2, "mn_ext": 8.5,
                "sel_co": 8.13, "sel_ni": 11.53, "purity": 96.8
            },
            # Levulinic acid + Choline chloride
            {
                "hbd_name": "levulinic_acid", "hbd_smiles": "CC(=O)CCC(=O)O",
                "hba_name": "choline_chloride", "hba_smiles": "C[N+](C)(C)CCO.[Cl-]",
                "molar_ratio": 1.0, "water_content": 5.0,
                "temperature": 80.0, "time_hours": 4.0, "sl_ratio": 0.02,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "LCO",
                "li_ext": 74.8, "co_ext": 10.5, "ni_ext": 7.2, "mn_ext": 9.5,
                "sel_co": 7.12, "sel_ni": 10.39, "purity": 96.2
            },
            # Low temperature experiments
            {
                "hbd_name": "citric_acid", "hbd_smiles": "C(C(=O)O)(C(C(=O)O)O)O",
                "hba_name": "choline_chloride", "hba_smiles": "C[N+](C)(C)CCO.[Cl-]",
                "molar_ratio": 1.0, "water_content": 5.0,
                "temperature": 40.0, "time_hours": 8.0, "sl_ratio": 0.02,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "LCO",
                "li_ext": 68.5, "co_ext": 8.2, "ni_ext": 5.5, "mn_ext": 7.8,
                "sel_co": 8.35, "sel_ni": 12.45, "purity": 97.2
            },
            {
                "hbd_name": "citric_acid", "hbd_smiles": "C(C(=O)O)(C(C(=O)O)O)O",
                "hba_name": "choline_chloride", "hba_smiles": "C[N+](C)(C)CCO.[Cl-]",
                "molar_ratio": 1.0, "water_content": 5.0,
                "temperature": 25.0, "time_hours": 12.0, "sl_ratio": 0.02,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "LCO",
                "li_ext": 52.3, "co_ext": 5.5, "ni_ext": 3.8, "mn_ext": 5.2,
                "sel_co": 9.51, "sel_ni": 13.76, "purity": 97.8
            },
            # Different S/L ratios
            {
                "hbd_name": "citric_acid", "hbd_smiles": "C(C(=O)O)(C(C(=O)O)O)O",
                "hba_name": "choline_chloride", "hba_smiles": "C[N+](C)(C)CCO.[Cl-]",
                "molar_ratio": 1.0, "water_content": 5.0,
                "temperature": 80.0, "time_hours": 4.0, "sl_ratio": 0.01,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "LCO",
                "li_ext": 96.5, "co_ext": 18.5, "ni_ext": 12.2, "mn_ext": 16.5,
                "sel_co": 5.22, "sel_ni": 7.91, "purity": 93.2
            },
            {
                "hbd_name": "citric_acid", "hbd_smiles": "C(C(=O)O)(C(C(=O)O)O)O",
                "hba_name": "choline_chloride", "hba_smiles": "C[N+](C)(C)CCO.[Cl-]",
                "molar_ratio": 1.0, "water_content": 5.0,
                "temperature": 80.0, "time_hours": 4.0, "sl_ratio": 0.05,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "LCO",
                "li_ext": 78.2, "co_ext": 10.5, "ni_ext": 7.2, "mn_ext": 9.8,
                "sel_co": 7.45, "sel_ni": 10.86, "purity": 96.5
            },
            # NMC battery type
            {
                "hbd_name": "malic_acid", "hbd_smiles": "C(C(C(=O)O)O)C(=O)O",
                "hba_name": "choline_chloride", "hba_smiles": "C[N+](C)(C)CCO.[Cl-]",
                "molar_ratio": 1.0, "water_content": 5.0,
                "temperature": 80.0, "time_hours": 4.0, "sl_ratio": 0.02,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "NMC",
                "li_ext": 78.5, "co_ext": 18.5, "ni_ext": 22.5, "mn_ext": 20.2,
                "sel_co": 4.24, "sel_ni": 3.49, "purity": 88.5
            },
            # LFP battery type
            {
                "hbd_name": "citric_acid", "hbd_smiles": "C(C(=O)O)(C(C(=O)O)O)O",
                "hba_name": "choline_chloride", "hba_smiles": "C[N+](C)(C)CCO.[Cl-]",
                "molar_ratio": 1.0, "water_content": 5.0,
                "temperature": 80.0, "time_hours": 4.0, "sl_ratio": 0.02,
                "stirring_speed": 200, "particle_size": 100, "battery_type": "LFP",
                "li_ext": 91.2, "co_ext": 2.5, "ni_ext": 1.8, "mn_ext": 3.2,
                "sel_co": 36.48, "sel_ni": 50.67, "purity": 99.2
            },
        ]
        
        inserted_count = 0
        for data in sample_data:
            # Check if this DES already exists
            cursor = self.conn.cursor()
            cursor.execute("""
                SELECT id FROM des_recipes 
                WHERE hbd_name = ? AND hba_name = ? 
                AND molar_ratio = ? AND water_content = ?
            """, (data["hbd_name"], data["hba_name"], 
                  data["molar_ratio"], data["water_content"]))
            
            existing = cursor.fetchone()
            if existing:
                des_id = existing["id"]
            else:
                des_id = self.insert_des(
                    hbd_name=data["hbd_name"],
                    hbd_smiles=data["hbd_smiles"],
                    hba_name=data["hba_name"],
                    hba_smiles=data["hba_smiles"],
                    molar_ratio=data["molar_ratio"],
                    water_content=data["water_content"]
                )
            
            # Insert experiment
            exp_id = self.insert_experiment(
                des_id=des_id,
                temperature=data["temperature"],
                time_hours=data["time_hours"],
                solid_liquid_ratio=data["sl_ratio"],
                stirring_speed=data["stirring_speed"],
                particle_size=data["particle_size"],
                battery_type=data["battery_type"]
            )
            
            # Insert result
            self.insert_result(
                experiment_id=exp_id,
                li_extraction_rate=data["li_ext"],
                co_extraction_rate=data["co_ext"],
                ni_extraction_rate=data["ni_ext"],
                mn_extraction_rate=data["mn_ext"],
                li_selectivity_over_co=data["sel_co"],
                li_selectivity_over_ni=data["sel_ni"],
                purity=data["purity"]
            )
            
            inserted_count += 1
        
        logger.info(f"Inserted {inserted_count} sample data points")
        return inserted_count


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    db = DESDatabase()
    count = db.insert_sample_data()
    print(f"Database initialized with {count} sample data points")
    
    # Quick verification
    df = db.export_to_dataframe()
    print(f"\nDataset shape: {df.shape}")
    print(f"\nLi extraction rate stats:")
    print(df["li_extraction_rate"].describe())
    print(f"\nUnique DES recipes: {df['des_id'].nunique()}")
    print(f"\nHBD distribution:")
    print(df["hbd_name"].value_counts())
    
    db.close()
