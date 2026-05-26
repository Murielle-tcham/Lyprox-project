# -*- coding: utf-8 -*-
"""Script de preparation des donnees pour l'entrainement du modele sein.

Ce script :
1. Charge les donnees depuis la base Django locale (via DatasetModel)
2. Ajoute la colonne (patient, core, molecular_subtype) requise par le modele
3. Ajoute la colonne t_stage au format attendu par lymph
4. Calcule la colonne max_llh (combinaison de toutes les modalites)
5. Sauvegarde le resultat dans data.csv (dans ce meme dossier)

A relancer a chaque fois que vous mettez a jour les donnees (lyprox add_datasets).

Utilisation (depuis la racine du projet) :
    python training/breast/prepare_data.py

--- Logique max_llh ---
Pour chaque patient et chaque LNL, on combine toutes les modalites disponibles
via un rapport de vraisemblance (likelihood ratio) :

    LR = product over modalities m with observation o_m:
        if o_m = True  : LR *= sens_m / (1 - spec_m)
        if o_m = False : LR *= (1 - sens_m) / spec_m
        if o_m = None  : LR *= 1  (pas d information)

    max_llh = True  si LR > 1  (invasion plus vraisemblable)
    max_llh = False si LR < 1  (sain plus vraisemblable)
    max_llh = None  si toutes les obs sont None (pas de donnees)
"""

import os
import sys

import django
import numpy as np
import pandas as pd

# Ajoute la racine du projet au path pour importer lyprox
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "lyprox.settings")
django.setup()

from lyprox.dataexplorer.models import DatasetModel  # noqa: E402

# ------------------------------------------------------------------------------
# Spec/sens des modalites (valeurs de la litterature)
# Seules les modalites presentes dans les donnees sont listees ici.
# ------------------------------------------------------------------------------
MODALITY_PARAMS = {
    "pathology":            {"spec": 1.00, "sens": 1.00},
    "SLNB":                 {"spec": 0.95, "sens": 0.95},
    "ultrasound":           {"spec": 0.80, "sens": 0.80},
    "MRI":                  {"spec": 0.88, "sens": 0.84},
    "FNA":                  {"spec": 0.95, "sens": 0.85},
    "PET":                  {"spec": 0.86, "sens": 0.79},
    "CT":                   {"spec": 0.76, "sens": 0.81},
    "pCT":                  {"spec": 0.86, "sens": 0.81},
    "diagnostic_consensus": {"spec": 0.86, "sens": 0.81},
}

LNL_COLUMNS = ["I", "II", "III", "IV", "IMC", "Rotter"]

# ------------------------------------------------------------------------------
# 1. Chargement des donnees depuis la base Django locale
# ------------------------------------------------------------------------------
print("Chargement des donnees depuis la base Django locale...")
dataset = DatasetModel.objects.get(subsite="breast")
df = dataset.load_dataframe()
print(f"  -> {len(df)} patients, {len(df.columns)} colonnes.")

# ------------------------------------------------------------------------------
# 2. Conversion du sous-type moleculaire
# ------------------------------------------------------------------------------
SUBTYPE_MAPPING = {
    "Luminal A":       "luminal_a",
    "Luminal B":       "luminal_b",
    "HER2+":           "her2_pos",
    "Triple negative": "triple_neg",
}

source_col = ("tumor", "core", "subtype")
target_col = ("patient", "core", "molecular_subtype")

if source_col not in df.columns:
    raise KeyError(f"Colonne source introuvable : {source_col}")

df[target_col] = df[source_col].str.strip().map(SUBTYPE_MAPPING)

unrecognized = df[target_col].isna() & df[source_col].notna()
if unrecognized.any():
    bad = df.loc[unrecognized, source_col].unique().tolist()
    print(f"  [!] Sous-types non reconnus (seront ignores) : {bad}")

print("\nDistribution des sous-types :")
for subtype, count in df[target_col].value_counts(dropna=False).items():
    print(f"  {subtype or 'NaN':<15} : {count} patients")

# ------------------------------------------------------------------------------
# 3. Compatibilite lymph : colonne t_stage au format ('tumor', '1', 't_stage')
# ------------------------------------------------------------------------------
OLD_T_COL = ("tumor", "1", "t_stage")
NEW_T_COL = ("tumor", "core", "t_stage")

if NEW_T_COL in df.columns and OLD_T_COL not in df.columns:
    df[OLD_T_COL] = df[NEW_T_COL]
    print(f"\nColonne t_stage ajoutee au format lymph : {OLD_T_COL}")
elif OLD_T_COL not in df.columns:
    raise KeyError(f"Colonne t_stage introuvable.")

# ------------------------------------------------------------------------------
# 4. Calcul de max_llh
#
# Pour chaque LNL, on combine toutes les modalites disponibles par rapport
# de vraisemblance (LR). Le resultat est stocke sous ('max_llh', 'ipsi', LNL).
# ------------------------------------------------------------------------------
print("\nCalcul de max_llh :")

available_modalities = [
    m for m in MODALITY_PARAMS
    if m in df.columns.get_level_values(0)
]
print(f"  Modalites trouvees dans les donnees : {available_modalities}")

for lnl in LNL_COLUMNS:
    log_lr = pd.Series(np.zeros(len(df)), index=df.index)
    any_obs = pd.Series(False, index=df.index)

    for mod in available_modalities:
        spec = MODALITY_PARAMS[mod]["spec"]
        sens = MODALITY_PARAMS[mod]["sens"]

        try:
            obs = df[mod]["ipsi"][lnl]
        except KeyError:
            continue  # ce LNL n'est pas dans cette modalite

        obs_bool = obs.map({True: True, False: False, 1: True, 0: False})

        mask_true  = obs_bool == True   # noqa: E712
        mask_false = obs_bool == False  # noqa: E712

        log_lr[mask_true]  += np.log(sens / (1.0 - spec + 1e-12))
        log_lr[mask_false] += np.log((1.0 - sens + 1e-12) / spec)
        any_obs[mask_true | mask_false] = True

    max_llh_col = pd.array(
        [
            (True if log_lr[i] > 0 else False) if any_obs[i] else pd.NA
            for i in df.index
        ],
        dtype=pd.BooleanDtype(),
    )
    df[("max_llh", "ipsi", lnl)] = max_llh_col

# Resume
print(f"  Colonne max_llh calculee pour les LNLs : {LNL_COLUMNS}")
for lnl in LNL_COLUMNS:
    col = df[("max_llh", "ipsi", lnl)]
    n_true  = (col == True).sum()   # noqa: E712
    n_false = (col == False).sum()  # noqa: E712
    n_none  = col.isna().sum()
    print(f"    {lnl:<8}: {n_true} True, {n_false} False, {n_none} None")

# ------------------------------------------------------------------------------
# 5. Verification des colonnes LNL
# ------------------------------------------------------------------------------
present_lnls = df.columns.get_level_values(2).unique().tolist()
missing = [l for l in LNL_COLUMNS if l not in present_lnls]
if missing:
    print(f"\n  [!] Colonnes LNL manquantes : {missing}")
else:
    print(f"\nLNLs requis presents : {LNL_COLUMNS} [OK]")

# ------------------------------------------------------------------------------
# 6. Sauvegarde en CSV
# ------------------------------------------------------------------------------
output_path = os.path.join(os.path.dirname(__file__), "data.csv")
df.to_csv(output_path, index=False)
print(f"\nFichier sauvegarde : {output_path}")
print(f"  Patients : {len(df)}")
print(f"  Colonnes : {len(df.columns)}")
print("\nPret pour l'entrainement.")
