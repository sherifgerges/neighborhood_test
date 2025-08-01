#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from scipy.stats import fisher_exact

"""
Spatial Enrichment Analysis of Missense Variants in ATP2B2
-----------------------------------------------------------

This script identifies three-dimensional clustering of missense variants
in the ATP2B2 protein using AlphaFold-predicted structure and variant data.

It performs:
- Filtering of high-confidence residues (pLDDT > 50)
- Construction of interatomic distance matrix
- Neighborhood-level Fisher’s exact tests for case variant enrichment

REQUIRED FILES:
---------------
1. PDB structure file of ATP2B2 (AlphaFold-predicted)
   - Format: .pdb
   - Example: `atp2b2_model.pdb`

2. PAE (Predicted Aligned Error) scores
   - Format: tab-separated `.tsv` file with shape [N_residues x N_residues]
   - Example: `pae.scores_atp2b2_wt_dec2024_model_0.tsv`
   - Must be saved in a subfolder called `data/`

3. Variant file (as pandas DataFrame)
   - Must contain the following columns:
     * `aa_pos`: integer residue position (1-based)
     * `is_case`: binary indicator (1 = case, 0 = control)

DEPENDENCIES:
-------------
- numpy
- pandas
- biopython
- scipy

USAGE:
------
This script is intended to be imported into a notebook or executed as a standalone analysis script.

The key function to run is:
    df_results = scan_test(df, pdb_file="atp2b2_model.pdb", radius=15)

This returns the original dataframe merged with p-values indicating spatial clustering.


"""


# ---------------------------------------------------------------
# Function: Compute all pairwise residue distances using atom-level resolution
# ---------------------------------------------------------------
def get_pairwise_distances(pdb_file):
    # Load PAE matrix (Predicted Aligned Error from AlphaFold)
    pae_scores = pd.read_csv("data/pae.scores_atp2b2_wt_dec2024_model_0.tsv", sep="\t").values

    # Load structure from PDB
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("protein", pdb_file)

    # Extract coordinates for all atoms in each residue
    residue_atoms = []
    for model in structure:
        for chain in model:
            for residue in chain:
                atom_coords = [atom.get_coord() for atom in residue]
                residue_atoms.append(atom_coords)

    num_residues = len(residue_atoms)
    pairwise_distances = np.full((num_residues, num_residues), np.inf)

    # Compute minimum distance between any pair of atoms between two residues
    for i in range(num_residues):
        for j in range(i + 1, num_residues):
            distances = np.linalg.norm(
                np.array(residue_atoms[i])[:, np.newaxis, :] - np.array(residue_atoms[j])[np.newaxis, :, :],
                axis=-1
            )
            min_distance = np.min(distances)
            pairwise_distances[i, j] = min_distance
            pairwise_distances[j, i] = min_distance

    # Inflate distances for low-confidence PAE residue pairs
    for i in range(pairwise_distances.shape[0]):
        for j in range(pairwise_distances.shape[1]):
            if i != j and pae_scores[i, j] > 15 and pae_scores[j, i] > 15:
                pairwise_distances[i, j] = 1000
                pairwise_distances[j, i] = 1000

    return pairwise_distances

# ---------------------------------------------------------------
# Function: Perform spatial enrichment scan using Fisher’s exact test
# ---------------------------------------------------------------
def neighborhood_test(df, pdb_file, radius, print_neighborhoods=False):
    """
    Identifies spatial enrichment of case variants using 3D distances.
    Filters out low-confidence regions based on pLDDT, builds local variant
    neighborhoods, and uses Fisher's exact test to identify significant clustering.
    """

    # Load structure and extract per-residue pLDDT (stored in B-factors)
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("protein", pdb_file)

    residue_plddt = {}
    for model in structure:
        for chain in model:
            for residue in chain:
                residue_id = residue.get_id()[1]
                avg_plddt = np.mean([atom.bfactor for atom in residue])
                residue_plddt[residue_id] = avg_plddt

    # Filter for high-confidence residues
    valid_residues = {res_id for res_id, avg_plddt in residue_plddt.items() if avg_plddt > 50}
    initial_count = len(df)
    df_filtered = df[df.aa_pos.isin(valid_residues)].copy()
    final_count = len(df_filtered)

    print(f"Residues before filtering: {initial_count}")
    print(f"Residues after filtering: {final_count}")
    print(f"Residues dropped: {initial_count - final_count}")

    # Bonferroni correction for multiple testing
    num_residues = df_filtered['aa_pos'].nunique()
    p_cutoff = 0.05 / num_residues if num_residues > 0 else np.nan
    print(f"Number of residues to test: {num_residues}")
    print(f"Bonferroni cutoff is {p_cutoff}")

    # Compute 3D distance matrix
    pairwise_distances = get_pairwise_distances(pdb_file)

    # Count global number of case/control variants
    n_case = df['is_case'].sum()
    n_ctrl = (1 - df['is_case']).sum()
    pval_dict = {}

    # Scan across each residue's neighborhood
    for r in df.aa_pos:
        neighborhood = np.where(pairwise_distances[r - 1, :] <= radius)[0] + 1
        df_temp = df.copy()
        df_temp['in_neighborhood'] = df_temp.aa_pos.isin(neighborhood)

        nbhd_case = df_temp.loc[df_temp.in_neighborhood, 'is_case'].sum()
        nbhd_ctrl = (1 - df_temp.loc[df_temp.in_neighborhood, 'is_case']).sum()

        contingency_table = [
            [nbhd_case, nbhd_ctrl],
            [n_case - nbhd_case, n_ctrl - nbhd_ctrl]
        ]

        if nbhd_case + nbhd_ctrl == 0:
            continue

        _, p_value = fisher_exact(contingency_table, alternative='greater')
        pval_dict[r] = p_value

        if p_value < p_cutoff:
            print(r, p_value)
            if print_neighborhoods:
                print(df_temp[df_temp.in_neighborhood])

    # Build residue-level stats table
    df_pvals = pd.DataFrame.from_dict(pval_dict, orient='index', columns=['p_value']).reset_index()
    df_pvals.rename(columns={'index': 'aa_pos'}, inplace=True)

    # Merge p-values into original dataframe
    df_results = df.merge(df_pvals, on='aa_pos', how='left')
    df_results = df_results.drop(columns=["ddG"], errors="ignore")


    return df_results

#run the function using a pdb object. 

pdb_file = './data/fold_atp2b2_model_0.pdb'
# Example usage
df = get_schema_asd_from_mark()
radius = 15

# Call the neighborhood test function
result = neighborhood_test(df, pdb_file, radius)

