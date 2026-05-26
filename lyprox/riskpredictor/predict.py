"""Module for functions to predict the risk of lymphatic progression.

The code in this module is utilized by the `views.render_risk_prediction` and
`views.render_risk_prediction` functions of the `riskpredictor` app to compute the
risk of lymphatic progression for a given diagnosis.
"""

import logging
import time
from collections.abc import Container
from typing import Annotated, Any, Literal, TypeVar

import numpy as np
from lydata.utils import ModalityConfig
from lymph.models import HPVUnilateral, Midline, Unilateral
from lymph.types import Model
from lyscripts.configs import DiagnosisConfig, add_modalities
from pydantic import AfterValidator, BaseModel, create_model

from lyprox.dataexplorer.query import make_ensure_keys_validator
from lyprox.riskpredictor.models import CheckpointModel

logger = logging.getLogger(__name__)


NullableBoolPercents = Annotated[
    dict[Literal[True, False, None], float],
    AfterValidator(make_ensure_keys_validator([True, False, None])),
]
"""Keys may be ``True``, ``False``, or ``None``, while values are the counts of each."""


def compute_posteriors(
    model: Model,
    priors: np.ndarray,
    diagnosis: DiagnosisConfig,
    midext: bool | None = None,
    specificity: float = 0.9,
    sensitivity: float = 0.9,
    subtype: str | None = None,      #paramètre ajouté pour le cas du cancer du sein
) -> np.ndarray:
    """Compute the posterior state dists for the given model, priors, and diagnosis."""
    modality_config = ModalityConfig(spec=specificity, sens=sensitivity)
    model = add_modalities(model=model, modalities={"D": modality_config})
    posteriors = []
    midext_kwarg = {"midext": midext} if isinstance(model, Midline) else {}

    """Fonction modifiée
    if isinstance(model, Unilateral | HPVUnilateral):
        diagnosis = diagnosis.ipsi
    else:
        diagnosis = diagnosis.model_dump()
    """

    #Fonction adaptée pour le sein
    from lyprox.riskpredictor.breast_model import MolecularSubtypeUnilateral

    if isinstance(model, Unilateral | HPVUnilateral | MolecularSubtypeUnilateral):
        diagnosis = diagnosis.ipsi
    else:
        diagnosis = diagnosis.model_dump()

    #Definition du paramètre spécifique pour le cancer du sein
    subtype_kwarg = {"subtype": subtype} if subtype is not None else {}

    for prior in priors:
        posterior = model.posterior_state_dist(
            given_state_dist=prior,
            given_diagnosis=diagnosis,
            **midext_kwarg,
            **subtype_kwarg, #paramètre du sein rajouté
        )
        posteriors.append(posterior)

    return np.stack(posteriors)


def assemble_diagnosis(
    form_data: dict[str, Any],
    lnls: list[str],
    modality: str = "D",
) -> DiagnosisConfig:
    """Create a `DiagnosisConfig` object from the cleaned form data."""
    diagnosis_dict = {}

    for side in ["ipsi", "contra"]:
        diagnosis_dict[side] = {modality: {}}
        for lnl in lnls:
            if f"{side}_{lnl}" not in form_data:
                continue
            diagnosis_dict[side][modality][lnl] = form_data[f"{side}_{lnl}"]

    return DiagnosisConfig(**diagnosis_dict)


def collect_risk_stats(
    risk_values: np.ndarray,
) -> dict[Literal[True, None, False], float]:
    """For an array of ``risk_values``, collect the mean and std for each risk type.

    The format is chosen like the `lyprox.dataexplorer.query.Statistics` object that
    collects how many patients had ``True``, ``None``, or ``False`` involvement for a
    given LNL. In this case, we construct the returned dictionary like this:

    .. code-block:: python

        {
            True: 26.3,   # Risk of involvement minus half the standard deviation
            None: 5.2,    # The standard deviation of the risk
            False: 68.5,  # Remaining number to sum to 100
        }

    This format is compatible with the `lyprox.dataexplorer.query.Statistics` object
    and thus also with the HTML templates used in the `dataexplorer` app.
    """
    risk_values = 100 * np.array(risk_values)
    mean = np.mean(risk_values, axis=0)
    std = np.std(risk_values, axis=0)
    return {
        True: mean - std / 2,
        None: std,
        False: 100 - (mean + std / 2),
    }


def create_risks_fields_and_kwargs(
    model: Model,
    state_dists: np.ndarray,
    lnls: list[str],
    keys_to_consider: Container[str],
    subtype: str | None = None,      # paramètre ajoutée pour le cancer du sein
) -> tuple[dict[str, tuple[type, ...]], dict[str, dict]]:

    #Création du paamètre spécifique pour le cancer du sein
    subtype_kwarg = {"subtype": subtype} if subtype is not None else {}
    """Create the fields and kwargs for dynamically created pydantic ``Risks`` model."""
    fields, kwargs = {}, {}
    for side in ["ipsi", "contra"]:
        for lnl in lnls:
            key = f"{side}_{lnl}"
            if key not in keys_to_consider:
                continue

            #if isinstance(model, Unilateral | HPVUnilateral): ## spécifique au cancer du sein
            from lyprox.riskpredictor.breast_model import MolecularSubtypeUnilateral
            if isinstance(model, Unilateral | HPVUnilateral | MolecularSubtypeUnilateral):
                involvement = {lnl: True}
            else:
                involvement = {side: {lnl: True}}

            kwargs[key] = collect_risk_stats(
                [
                    model.marginalize(
                        involvement=involvement,
                        given_state_dist=dist,
                        **subtype_kwarg,  # oaramètre ajouter pour le cancer du sein
                    )
                    for dist in state_dists
                ]
            )
            fields[key] = (NullableBoolPercents, ...)

    return fields, kwargs


BaseModelT = TypeVar("BaseModelT", bound=BaseModel)


def compute_risks(
    checkpoint: CheckpointModel,
    form_data: dict[str, Any],
    lnls: list[str],
) -> BaseModelT:
    """Compute the risks for the given checkpoint and form data.

    Returns an instance of a dynamically created pydantic `BaseModel` class that has
    fields like ``ipsi_II`` or ``contra_III``. In these fields, it stores the risk in
    dictionaries returned by the `collect_risk_stats` function.
    """
    start_time = time.perf_counter()

    subtype = form_data.get("subtype", None)  # paramètre ajouté
    model = checkpoint.construct_model()
    priors = checkpoint.compute_priors(t_stage=form_data["t_stage"],subtype=subtype,) #subtype est le paramètre ajouté pour le cancer du sein
    diagnosis = assemble_diagnosis(form_data=form_data, lnls=lnls)

    posteriors = compute_posteriors(
        model=model,
        priors=priors,
        diagnosis=diagnosis,
        #midext=form_data["midext"], # qui est spécifique pour le cancer du cou
        midext=form_data.get("midext", None), #On rajoute None à midext car le formulaire sein n'a pas de champ midext
        specificity=form_data["specificity"],
        sensitivity=form_data["sensitivity"],
        subtype=subtype, #Paramètre ajouté pour le cancer du sein
    )
    fields, kwargs = create_risks_fields_and_kwargs(
        model=model,
        state_dists=posteriors,
        lnls=lnls,
        keys_to_consider=form_data,
        subtype=subtype, #paramètre ajouté pour le cancer du sein
    )
    Risks = create_model("Risks", __base__=BaseModel, **fields)  # noqa: N806
    risks = Risks(**kwargs)

    stop_time = time.perf_counter()
    logger.info(f"Risk computation took {stop_time - start_time:.2f}s.")
    return risks
