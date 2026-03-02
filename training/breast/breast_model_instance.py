"""Instancie le modèle MolecularSubtypeUnilateral pour le cancer du sein.

Ce fichier est chargé par lyscripts via la clé `external_file` du config.yaml.
Il doit obligatoirement définir une variable nommée `model`.

Graphe lymphatique utilisé (noms correspondant exactement aux colonnes des données) :

    T ──► I ──► II ──► III ──► IV
    │     │               ▲
    │     └──► Rotter ────┘
    │
    └──► IMC ──────────────► IV
"""

from lyprox.riskpredictor.breast_model import MolecularSubtypeUnilateral

# Topologie du réseau lymphatique du sein.
# Les noms des LNLs doivent correspondre exactement aux colonnes de data.csv.
#   I, II, III, IV : niveaux axillaires
#   IMC            : chaîne mammaire interne
#   Rotter         : ganglion interpectoral (de Rotter)
breast_graph = {
    ("tumor", "T"):    ["I", "IMC"],
    ("lnl", "I"):      ["II", "Rotter"],
    ("lnl", "II"):     ["III"],
    ("lnl", "III"):    ["IV"],
    ("lnl", "IV"):     [],
    ("lnl", "IMC"):    ["IV"],
    ("lnl", "Rotter"): ["III"],
}

# Le modèle est créé en mode binaire : chaque LNL est soit sain (0) soit atteint (1).
# uni_kwargs sont passés à chacun des 4 sous-modèles Unilateral.
model = MolecularSubtypeUnilateral.binary(
    graph_dict=breast_graph,
    uni_kwargs={"max_time": 10},
)
