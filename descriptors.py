"""
Molecular Descriptor Calculator for Deep Eutectic Solvent Systems.

This module computes molecular descriptors for hydrogen bond donors (HBDs)
and hydrogen bond acceptors (HBAs) used in deep eutectic solvents. These
descriptors serve as features for machine learning models predicting
lithium extraction efficiency from spent lithium-ion batteries.

The descriptors capture key physicochemical properties that influence DES
formation and metal extraction ability:
- Molecular size and shape (MW, TPSA, rotatable bonds)
- Hydrophobicity (LogP)
- Hydrogen bonding capacity (HBD/HBA counts)
- Acid-base properties (pKa estimates)
- Intermolecular interaction potential
"""

import logging
from typing import Dict, List, Tuple, Optional
import numpy as np

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
    from rdkit.Chem.rdMolDescriptors import CalcTPSA
    RDKit_AVAILABLE = True
except ImportError:
    RDKit_AVAILABLE = False
    Chem = None
    Descriptors = None

logger = logging.getLogger(__name__)

# Approximate pKa values for common functional groups
# Used when RDKit cannot calculate pKa directly
PKA_ESTIMATES = {
    "carboxylic_acid": 4.0,
    "phenol": 10.0,
    "alcohol": 16.0,
    "primary_amine": 10.5,
    "secondary_amine": 11.0,
    "tertiary_amine": 10.0,
    "quaternary_ammonium": None,  # Always charged
    "sulfonic_acid": -2.0,
    "phosphoric_acid": 2.1,
    "amide": 15.0,
    "imidazole": 7.0,
    "thiol": 10.5,
}


class DescriptorCalculator:
    """
    Calculate molecular descriptors for DES components.
    
    Uses RDKit for standard molecular descriptors and implements custom
    calculations for DES-specific properties like hydrogen bonding capacity
    and acid-base interaction strength.
    
    The calculated descriptors are designed to capture the key factors
    affecting DES-metal interactions:
    1. Coordinating ability (H-bond donors/acceptors)
    2. Acidity (for metal oxide dissolution)
    3. Molecular size (affects diffusion and viscosity)
    4. Hydrophobicity (affects phase behavior)
    """
    
    def __init__(self):
        """Initialize the descriptor calculator."""
        if not RDKit_AVAILABLE:
            logger.warning("RDKit not available. Some descriptors will use estimates.")
        self._mol_cache = {}
    
    def _get_mol_from_smiles(self, smiles: str) -> Optional[Chem.Mol]:
        """
        Convert SMILES to RDKit molecule with caching.
        
        Args:
            smiles: SMILES string
            
        Returns:
            RDKit Mol object or None if invalid
        """
        if smiles in self._mol_cache:
            return self._mol_cache[smiles]
        
        if not RDKit_AVAILABLE or Chem is None:
            return None
        
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol:
                mol = Chem.AddHs(mol)
                self._mol_cache[smiles] = mol
            return mol
        except Exception as e:
            logger.error(f"Error parsing SMILES '{smiles}': {e}")
            return None
    
    def calculate_molecular_descriptors(self, smiles: str) -> Dict[str, float]:
        """
        Calculate comprehensive molecular descriptors for a compound.
        
        Computes 8 key descriptors that characterize the molecular properties
        relevant to DES formation and metal extraction:
        - MW: Molecular weight affects diffusion and viscosity
        - LogP: Partition coefficient indicates hydrophobicity
        - HBD_count: Number of hydrogen bond donors (OH, NH groups)
        - HBA_count: Number of hydrogen bond acceptors (O, N atoms)
        - TPSA: Topological polar surface area correlates with solubility
        - rotatable_bonds: Molecular flexibility affects DES structure
        - ring_count: Aromatic/aliphatic rings affect stacking interactions
        - pKa_estimate: Acid dissociation constant for proton donation ability
        
        Args:
            smiles: SMILES string of the molecule
            
        Returns:
            dict: Molecular descriptors with keys:
                - mw: Molecular weight (g/mol)
                - logp: Wildman-Crippen LogP
                - hbd_count: Number of H-bond donors (Lipinski)
                - hba_count: Number of H-bond acceptors (Lipinski)
                - tpsa: Topological polar surface area (Ų)
                - rotatable_bonds: Number of rotatable bonds
                - ring_count: Number of rings
                - pka_estimate: Estimated pKa value
        """
        descriptors = {
            "mw": 0.0,
            "logp": 0.0,
            "hbd_count": 0,
            "hba_count": 0,
            "tpsa": 0.0,
            "rotatable_bonds": 0,
            "ring_count": 0,
            "pka_estimate": 7.0,
        }
        
        if not RDKit_AVAILABLE:
            logger.warning("RDKit not available, returning default descriptors")
            return descriptors
        
        mol = self._get_mol_from_smiles(smiles)
        if mol is None:
            logger.warning(f"Could not parse SMILES: {smiles}")
            return descriptors
        
        try:
            descriptors["mw"] = Descriptors.MolWt(mol)
            descriptors["logp"] = Descriptors.MolLogP(mol)
            descriptors["hbd_count"] = Lipinski.NumHDonors(mol)
            descriptors["hba_count"] = Lipinski.NumHAcceptors(mol)
            descriptors["tpsa"] = CalcTPSA(mol)
            descriptors["rotatable_bonds"] = Lipinski.NumRotatableBonds(mol)
            descriptors["ring_count"] = Descriptors.NumRings(mol)
            
            # Estimate pKa based on functional groups
            descriptors["pka_estimate"] = self._estimate_pka(mol, smiles)
            
        except Exception as e:
            logger.error(f"Error calculating descriptors: {e}")
        
        return descriptors
    
    def _estimate_pka(self, mol, smiles: str) -> float:
        """
        Estimate pKa based on functional group analysis.
        
        Uses a simplified approach based on the most acidic functional group
        present in the molecule. For DES applications, the acidic proton
        donation ability is crucial for dissolving metal oxides from battery
        cathodes.
        
        The estimation follows the principle that the lowest pKa functional
        group dominates the acid behavior in DES systems.
        
        Args:
            mol: RDKit Mol object
            smiles: SMILES string for fallback estimation
            
        Returns:
            float: Estimated pKa value
        """
        if mol is None:
            return 7.0
        
        try:
            # Detect functional groups using SMARTS patterns
            carboxylic_acid = Chem.MolFromSmarts("C(=O)[OH]")
            phenol = Chem.MolFromSmarts("c[OH]")
            alcohol = Chem.MolFromSmarts("[CH2][OH]")
            sulfonic_acid = Chem.MolFromSmarts("S(=O)(=O)[OH]")
            
            # Check for carboxylic acid (most common acidic group in DES HBDs)
            if mol.HasSubstructMatch(carboxylic_acid):
                # Count carboxylic acids for polyprotic acids
                matches = mol.GetSubstructMatches(carboxylic_acid)
                if len(matches) >= 2:
                    return 3.0  # Polyprotic acid (e.g., citric, oxalic)
                return 4.0  # Monoprotic carboxylic acid
            
            if mol.HasSubstructMatch(sulfonic_acid):
                return 2.0
            
            if mol.HasSubstructMatch(phenol):
                return 10.0
            
            if mol.HasSubstructMatch(alcohol):
                return 15.0
            
            # Check for quaternary ammonium (always charged, no pKa)
            quat_ammonium = Chem.MolFromSmarts("[N+](C)(C)C")
            if mol.HasSubstructMatch(quat_ammonium):
                return 14.0  # Effectively neutral in acid-base terms
            
            return 7.0  # Default neutral
            
        except Exception as e:
            logger.error(f"Error estimating pKa: {e}")
            return 7.0
    
    def calculate_des_features(self, hbd_smiles: str, hba_smiles: str,
                               molar_ratio: float, water_content: float) -> Dict[str, float]:
        """
        Calculate combined DES system features from HBD and HBA.
        
        Computes both individual molecular descriptors and interaction features
        that capture the synergistic effects between HBD and HBA components.
        These interaction features are critical because DES properties emerge
        from the hydrogen bonding network between components.
        
        Interaction features include:
        - Property differences (MW, LogP, TPSA, pKa) between HBD and HBA
        - Compatibility score based on complementary H-bonding
        - Acid-base strength difference (driving force for DES formation)
        
        Args:
            hbd_smiles: SMILES of hydrogen bond donor
            hba_smiles: SMILES of hydrogen bond acceptor
            molar_ratio: Molar ratio of HBD to HBA
            water_content: Water content percentage (0-100)
            
        Returns:
            dict: Combined DES features including:
                - Individual HBD and HBA descriptors (prefixed with hbd_/hba_)
                - System properties (molar_ratio, water_content)
                - Interaction features (property differences, compatibility)
        """
        # Calculate individual descriptors
        hbd_desc = self.calculate_molecular_descriptors(hbd_smiles)
        hba_desc = self.calculate_molecular_descriptors(hba_smiles)
        
        # Build feature dictionary with prefixed keys
        features = {}
        
        # HBD descriptors
        for key, value in hbd_desc.items():
            features[f"hbd_{key}"] = value
        
        # HBA descriptors
        for key, value in hba_desc.items():
            features[f"hba_{key}"] = value
        
        # System properties
        features["molar_ratio"] = molar_ratio
        features["water_content"] = water_content
        
        # Interaction features - property differences drive DES formation
        features["mw_diff"] = abs(hbd_desc["mw"] - hba_desc["mw"])
        features["logp_diff"] = abs(hbd_desc["logp"] - hba_desc["logp"])
        features["tpsa_diff"] = abs(hbd_desc["tpsa"] - hba_desc["tpsa"])
        features["pka_diff"] = abs(hbd_desc["pka_estimate"] - hba_desc["pka_estimate"])
        
        # HBD-HBA compatibility: higher when HBD donors complement HBA acceptors
        # This captures the hydrogen bonding network formation potential
        hbd_donors = hbd_desc["hbd_count"]
        hba_acceptors = hba_desc["hba_count"]
        hbd_acceptors = hbd_desc["hba_count"]
        hba_donors = hba_desc["hbd_count"]
        
        # Compatibility score: how well the H-bond donors and acceptors match
        if hbd_donors + hba_donors > 0:
            features["hbd_hba_compatibility"] = (
                min(hbd_donors, hba_acceptors) + min(hba_donors, hbd_acceptors)
            ) / (hbd_donors + hba_donors)
        else:
            features["hbd_hba_compatibility"] = 0.0
        
        # Acid-base strength difference (driving force for DES formation)
        # Larger pKa difference typically leads to stronger H-bonding
        features["acid_base_strength"] = features["pka_diff"] / (
            hbd_desc["pka_estimate"] + hba_desc["pka_estimate"] + 1e-6
        )
        
        return features
    
    def calculate_hydrogen_bond_capacity(self, hbd_smiles: str,
                                         hba_smiles: str) -> Dict[str, float]:
        """
        Estimate hydrogen bond donor and acceptor capacity of the DES.
        
        Hydrogen bonding is the fundamental interaction in DES formation.
        The strength and number of hydrogen bonds determine:
        - Melting point depression (DES formation)
        - Viscosity of the solvent
        - Coordinating ability toward metal ions
        - Selectivity in metal extraction
        
        This method estimates:
        - Donor strength: Total H-bond donating ability (weighted by acidity)
        - Acceptor strength: Total H-bond accepting ability
        - Total capacity: Combined H-bonding potential
        
        Args:
            hbd_smiles: SMILES of hydrogen bond donor
            hba_smiles: SMILES of hydrogen bond acceptor
            
        Returns:
            dict: Hydrogen bonding features:
                - h_bond_donor_strength: Weighted H-bond donor capacity
                - h_bond_acceptor_strength: Weighted H-bond acceptor capacity
                - h_bond_capacity_total: Combined H-bonding potential
        """
        hbd_desc = self.calculate_molecular_descriptors(hbd_smiles)
        hba_desc = self.calculate_molecular_descriptors(hba_smiles)
        
        # H-bond donor strength weighted by acidity
        # Lower pKa = stronger donor (more acidic proton)
        hbd_pka = hbd_desc["pka_estimate"]
        hba_pka = hba_desc["pka_estimate"]
        
        # Donor strength: more donors + lower pKa = stronger
        donor_weight_hbd = max(0, (14 - hbd_pka) / 14)  # Normalize to 0-1
        donor_weight_hba = max(0, (14 - hba_pka) / 14)
        
        h_bond_donor_strength = (
            hbd_desc["hbd_count"] * donor_weight_hbd +
            hba_desc["hbd_count"] * donor_weight_hba
        )
        
        # Acceptor strength: more acceptors + higher basicity = stronger
        # Basicity inversely related to pKa of conjugate acid
        acceptor_weight_hbd = max(0, hbd_pka / 14)
        acceptor_weight_hba = max(0, hba_pka / 14)
        
        h_bond_acceptor_strength = (
            hbd_desc["hba_count"] * acceptor_weight_hbd +
            hba_desc["hba_count"] * acceptor_weight_hba
        )
        
        # Total capacity
        h_bond_capacity_total = h_bond_donor_strength + h_bond_acceptor_strength
        
        return {
            "h_bond_donor_strength": h_bond_donor_strength,
            "h_bond_acceptor_strength": h_bond_acceptor_strength,
            "h_bond_capacity_total": h_bond_capacity_total,
        }
    
    def calculate_acidity_basicity_index(self, hbd_smiles: str,
                                         hba_smiles: str) -> Dict[str, float]:
        """
        Calculate acid-base interaction strength between HBD and HBA.
        
        The acid-base interaction is the primary driving force for DES formation
        and determines the solvent's ability to dissolve metal oxides. Stronger
        acids (lower pKa HBDs) are more effective at dissolving metal oxides
        from spent battery cathodes.
        
        The indices capture:
        - Overall acidity: Ability to protonate and dissolve metal oxides
        - Overall basicity: Ability to coordinate with metal cations
        - Interaction strength: Combined acid-base driving force
        
        Args:
            hbd_smiles: SMILES of hydrogen bond donor
            hba_smiles: SMILES of hydrogen bond acceptor
            
        Returns:
            dict: Acid-base indices:
                - acidity_index: Overall acidic strength
                - basicity_index: Overall basic strength
                - interaction_strength: Acid-base interaction magnitude
        """
        hbd_desc = self.calculate_molecular_descriptors(hbd_smiles)
        hba_desc = self.calculate_molecular_descriptors(hba_smiles)
        
        hbd_pka = hbd_desc["pka_estimate"]
        hba_pka = hba_desc["pka_estimate"]
        
        # Acidity index: lower pKa = higher acidity
        # Weighted by number of acidic protons (HBD count)
        acidity_index = (
            hbd_desc["hbd_count"] * max(0, (14 - hbd_pka) / 14) +
            hba_desc["hbd_count"] * max(0, (14 - hba_pka) / 14)
        )
        
        # Basicity index: higher pKa = higher basicity
        # Weighted by number of basic sites (HBA count)
        basicity_index = (
            hbd_desc["hba_count"] * max(0, hbd_pka / 14) +
            hba_desc["hba_count"] * max(0, hba_pka / 14)
        )
        
        # Interaction strength: product of acidity and basicity
        # Maximum when both are moderate (balanced acid-base pair)
        interaction_strength = acidity_index * basicity_index
        
        return {
            "acidity_index": acidity_index,
            "basicity_index": basicity_index,
            "interaction_strength": interaction_strength,
        }
    
    def calculate_viscosity_estimate(self, hbd_smiles: str, hba_smiles: str,
                                     molar_ratio: float) -> float:
        """
        Estimate DES viscosity based on molecular properties.
        
        Viscosity is a critical property affecting mass transfer during
        lithium extraction. High viscosity reduces diffusion rates and
        limits extraction kinetics.
        
        The estimation is based on empirical correlations:
        - Higher molecular weight → higher viscosity
        - More hydrogen bonds → higher viscosity
        - More rotatable bonds → lower viscosity (more flexible)
        - Higher TPSA → higher viscosity (more polar interactions)
        
        This is a rough estimate; actual DES viscosity should be measured.
        The estimate is useful for screening and optimization.
        
        Args:
            hbd_smiles: SMILES of hydrogen bond donor
            hba_smiles: SMILES of hydrogen bond acceptor
            molar_ratio: Molar ratio of HBD to HBA
            
        Returns:
            float: Estimated viscosity in centipoise (cP)
        """
        hbd_desc = self.calculate_molecular_descriptors(hbd_smiles)
        hba_desc = self.calculate_molecular_descriptors(hba_smiles)
        
        # Base viscosity from molecular weight
        avg_mw = (hbd_desc["mw"] + hba_desc["mw"]) / 2
        base_viscosity = 10 + avg_mw * 0.5
        
        # Hydrogen bonding contribution (major factor)
        total_hbonds = (hbd_desc["hbd_count"] + hbd_desc["hba_count"] +
                       hba_desc["hbd_count"] + hba_desc["hba_count"])
        hb_contribution = total_hbonds * 25
        
        # TPSA contribution (polar interactions)
        avg_tpsa = (hbd_desc["tpsa"] + hba_desc["tpsa"]) / 2
        tpsa_contribution = avg_tpsa * 0.5
        
        # Rotatable bonds reduce viscosity (more flexible molecules)
        avg_rot = (hbd_desc["rotatable_bonds"] + hba_desc["rotatable_bonds"]) / 2
        rot_reduction = avg_rot * 15
        
        # Molar ratio effect (optimal ratio gives lowest viscosity)
        ratio_factor = 1 + abs(molar_ratio - 2.0) * 0.1
        
        viscosity = (base_viscosity + hb_contribution + tpsa_contribution - 
                    rot_reduction) * ratio_factor
        
        return max(10, viscosity)  # Minimum 10 cP
    
    def get_all_features(self, experiment_data: Dict) -> Dict[str, float]:
        """
        Generate complete feature vector for ML model input.
        
        Combines all descriptor calculations with experimental conditions
        to produce a comprehensive feature vector. This is the main method
        used to prepare data for the prediction model.
        
        The feature vector includes:
        1. Molecular descriptors of HBD and HBA
        2. DES system features (molar ratio, water content, interactions)
        3. Hydrogen bonding capacity
        4. Viscosity estimate
        5. Experimental conditions (temperature, time, S/L ratio, etc.)
        6. Derived features (interactions between conditions)
        
        Args:
            experiment_data: Dictionary containing:
                - hbd_smiles: SMILES of HBD
                - hba_smiles: SMILES of HBA
                - molar_ratio: HBD:HBA molar ratio
                - water_content: Water percentage
                - temperature: Extraction temperature (°C)
                - time_hours: Extraction time (hours)
                - solid_liquid_ratio: S/L ratio (g/mL)
                - stirring_speed: Stirring speed (rpm)
                - particle_size: Particle size (mesh)
                
        Returns:
            dict: Complete feature vector for ML model
        """
        hbd_smiles = experiment_data["hbd_smiles"]
        hba_smiles = experiment_data["hba_smiles"]
        molar_ratio = experiment_data["molar_ratio"]
        water_content = experiment_data.get("water_content", 0.0)
        
        # Get all descriptor sets
        des_features = self.calculate_des_features(
            hbd_smiles, hba_smiles, molar_ratio, water_content
        )
        hb_features = self.calculate_hydrogen_bond_capacity(hbd_smiles, hba_smiles)
        viscosity = self.calculate_viscosity_estimate(hbd_smiles, hba_smiles, molar_ratio)
        
        # Combine all features
        features = {}
        features.update(des_features)
        features.update(hb_features)
        features["viscosity_estimate"] = viscosity
        
        # Add experimental conditions
        features["temperature"] = experiment_data.get("temperature", 60.0)
        features["time_hours"] = experiment_data.get("time_hours", 4.0)
        features["solid_liquid_ratio"] = experiment_data.get("solid_liquid_ratio", 0.02)
        features["stirring_speed"] = experiment_data.get("stirring_speed", 200.0)
        features["particle_size"] = experiment_data.get("particle_size", 100.0)
        
        # Derived features - interactions between experimental conditions
        features["temp_time_interaction"] = (
            features["temperature"] * features["time_hours"] / 100
        )
        features["sl_ratio_time"] = (
            features["solid_liquid_ratio"] * features["time_hours"] * 100
        )
        
        # Acidity vs viscosity ratio (affects extraction kinetics)
        if viscosity > 0:
            features["acidity_viscosity_ratio"] = (
                features.get("acidity_index", 1.0) / viscosity * 100
            )
        else:
            features["acidity_viscosity_ratio"] = 0.0
        
        return features


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    calc = DescriptorCalculator()
    
    # Test with citric acid + choline chloride
    hbd_smiles = "C(C(=O)O)(C(C(=O)O)O)O"
    hba_smiles = "C[N+](C)(C)CCO.[Cl-]"
    
    print("=== Citric Acid Descriptors ===")
    hbd_desc = calc.calculate_molecular_descriptors(hbd_smiles)
    for k, v in hbd_desc.items():
        print(f"  {k}: {v:.2f}")
    
    print("\n=== Choline Chloride Descriptors ===")
    hba_desc = calc.calculate_molecular_descriptors(hba_smiles)
    for k, v in hba_desc.items():
        print(f"  {k}: {v:.2f}")
    
    print("\n=== DES Features ===")
    des_features = calc.calculate_des_features(hbd_smiles, hba_smiles, 1.0, 5.0)
    for k, v in des_features.items():
        print(f"  {k}: {v:.2f}")
    
    print("\n=== Hydrogen Bond Capacity ===")
    hb = calc.calculate_hydrogen_bond_capacity(hbd_smiles, hba_smiles)
    for k, v in hb.items():
        print(f"  {k}: {v:.2f}")
    
    print("\n=== Viscosity Estimate ===")
    visc = calc.calculate_viscosity_estimate(hbd_smiles, hba_smiles, 1.0)
    print(f"  Estimated viscosity: {visc:.1f} cP")
    
    print("\n=== Full Feature Vector ===")
    exp_data = {
        "hbd_smiles": hbd_smiles,
        "hba_smiles": hba_smiles,
        "molar_ratio": 1.0,
        "water_content": 5.0,
        "temperature": 80.0,
        "time_hours": 4.0,
        "solid_liquid_ratio": 0.02,
        "stirring_speed": 200.0,
        "particle_size": 100.0,
    }
    features = calc.get_all_features(exp_data)
    print(f"  Total features: {len(features)}")
    for k, v in features.items():
        print(f"  {k}: {v:.2f}")
