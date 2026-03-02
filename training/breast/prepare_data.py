"""Script de préparation des données pour l'entraînement du modèle sein.

Ce script :
1. Charge les données depuis le dépôt GitHub (Murielle-tcham/lydata)
2. Ajoute la colonne (patient, core, molecular_subtype) requise par le modèle
3. Sauvegarde le résultat dans data.csv (dans ce même dossier)

À relancer à chaque fois que vous mettez à jour les données sur GitHub.

Utilisation :
    python prepare_data.py
"""

import pandas as pd
from lydata.loader import LyDataset

# ──────────────────────────────────────────────────────────────────────────────
# 1. Chargement des données depuis GitHub
# ──────────────────────────────────────────────────────────────────────────────
print("Chargement des données depuis GitHub...")
dataset = LyDataset(
    year=2025,
    institution="ULB",
    subsite="breast",
    repo_name="Murielle-tcham/lydata",
    ref="2025-ulb-breast",
)
df = dataset.get_dataframe(use_github=True)
print(f"  → {len(df)} patients chargés, {len(df.columns)} colonnes.")

# ──────────────────────────────────────────────────────────────────────────────
# 2. Conversion du sous-type moléculaire
#
# Dans vos données : ('tumor', 'core', 'subtype')
#   Valeurs actuelles → valeurs requises par le modèle
#   'Luminal A'      → 'luminal_a'
#   'Luminal B'      → 'luminal_b'
#   'HER2+'          → 'her2_pos'
#   'Triple negative'→ 'triple_neg'
#
# Le modèle cherche : ('patient', 'core', 'molecular_subtype')
# ──────────────────────────────────────────────────────────────────────────────
SUBTYPE_MAPPING = {
    "Luminal A":       "luminal_a",
    "Luminal B":       "luminal_b",
    "HER2+":           "her2_pos",
    "Triple negative": "triple_neg",
}

source_col = ("tumor", "core", "subtype")
target_col = ("patient", "core", "molecular_subtype")

if source_col not in df.columns:
    raise KeyError(
        f"Colonne source introuvable : {source_col}\n"
        "Vérifiez les colonnes de votre fichier sur GitHub."
    )

df[target_col] = df[source_col].str.strip().map(SUBTYPE_MAPPING)

# Vérification : signaler les valeurs non reconnues
unrecognized = df[target_col].isna() & df[source_col].notna()
if unrecognized.any():
    bad_values = df.loc[unrecognized, source_col].unique().tolist()
    print(f"  ⚠ Valeurs de sous-type non reconnues (seront ignorées) : {bad_values}")
    print(f"    Valeurs acceptées : {list(SUBTYPE_MAPPING.keys())}")

# Résumé de la distribution des sous-types
print("\nDistribution des sous-types :")
counts = df[target_col].value_counts(dropna=False)
for subtype, count in counts.items():
    print(f"  {subtype or 'NaN (non reconnu)':<15} : {count} patients")

# ──────────────────────────────────────────────────────────────────────────────
# 3. Vérification des colonnes LNL
#    Le modèle attend : I, II, III, IV, IMC, Rotter
# ──────────────────────────────────────────────────────────────────────────────
required_lnls = ["I", "II", "III", "IV", "IMC", "Rotter"]
present_lnls = df.columns.get_level_values(2).unique().tolist()
missing = [lnl for lnl in required_lnls if lnl not in present_lnls]
if missing:
    print(f"\n  ⚠ Colonnes LNL manquantes dans les données : {missing}")
else:
    print(f"\nLNLs requis présents : {required_lnls} ✓")

# ──────────────────────────────────────────────────────────────────────────────
# 4. Sauvegarde en CSV
# ──────────────────────────────────────────────────────────────────────────────
output_path = "data.csv"
df.to_csv(output_path)
print(f"\nFichier sauvegardé : {output_path}")
print(f"  Patients : {len(df)}")
print(f"  Colonnes : {len(df.columns)}")
print("\nPrêt pour l'entraînement.")
