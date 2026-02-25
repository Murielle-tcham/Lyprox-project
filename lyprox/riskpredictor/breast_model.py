"""Module for breast cancer molecular subtype lymphatic tumor progression models.

This module provides the :py:class:`MolecularSubtypeUnilateral` class that models
metastatic progression in breast cancer, stratified by molecular subtype
(Luminal A, Luminal B, HER2+, Triple Negative).

The architecture follows the same pattern as :py:class:`~lymph.models.HPVUnilateral`,
but generalizes from 2 sub-models (HPV+/HPV-) to 4 sub-models (one per subtype).

Tumor-to-LNL spread parameters are **different** per subtype (each subtype has its
own aggressiveness), while LNL-to-LNL spread parameters are **shared** across all
subtypes (the anatomical drainage structure is the same regardless of subtype).
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence
from functools import wraps
from typing import Any, Literal

import numpy as np
import pandas as pd

from lymph import diagnosis_times, modalities, models, types, utils

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
logger = logging.getLogger(__name__)

SUBTYPES = ("luminal_a", "luminal_b", "her2_pos", "triple_neg")
"""The four molecular subtypes of breast cancer."""

# Column in the patient DataFrame that stores the molecular subtype.
# Supports both old-style and new-style LyProX data formats.
_OLD_SUBTYPE_COL = ("patient", "#", "molecular_subtype")
_NEW_SUBTYPE_COL = ("patient", "core", "molecular_subtype")


def _get_subtype_column(patient_data: pd.DataFrame) -> tuple[str, str, str]:
    """Return the correct column tuple for the molecular subtype."""
    if _NEW_SUBTYPE_COL in patient_data.columns:
        return _NEW_SUBTYPE_COL
    if _OLD_SUBTYPE_COL in patient_data.columns:
        return _OLD_SUBTYPE_COL
    raise KeyError(
        "Patient data must contain a 'molecular_subtype' column under "
        f"either {_OLD_SUBTYPE_COL} or {_NEW_SUBTYPE_COL}."
    )


def select_subtype_model(method):
    """Decorate methods that delegate to the appropriate subtype model.

    The decorated method must be called with a ``subtype`` keyword argument
    that is one of the values in :py:data:`SUBTYPES`.
    """

    @wraps(method)
    def wrapper(self, *args, subtype: str | None = None, **kwargs):
        if subtype is None:
            raise ValueError(
                "Must provide 'subtype'. "
                f"Valid values: {', '.join(SUBTYPES)}."
            )
        if subtype not in SUBTYPES:
            raise ValueError(
                f"Unknown subtype '{subtype}'. "
                f"Valid values: {', '.join(SUBTYPES)}."
            )

        _model = getattr(self, subtype)
        return method(_model, *args, **kwargs)

    return wrapper


class MolecularSubtypeUnilateral(
    diagnosis_times.Composite,
    modalities.Composite,
    types.Model,
):
    """Model metastatic progression stratified by breast cancer molecular subtype.

    This creates four instances of :py:class:`~lymph.models.Unilateral`, one for
    each molecular subtype:

    - ``luminal_a``: Luminal A (HR+/HER2-, low Ki-67)
    - ``luminal_b``: Luminal B (HR+/HER2- high Ki-67, or HR+/HER2+)
    - ``her2_pos``: HER2+ (HR-/HER2+)
    - ``triple_neg``: Triple Negative (HR-/HER2-)

    Tumor-to-LNL spread parameters differ per subtype, while LNL-to-LNL spread
    parameters are shared (synchronized from ``luminal_a`` to the other subtypes).

    Example usage:

    .. code-block:: python

        breast_graph = {
            ("tumor", "T"):      ["AxI", "IMC", "Supra"],
            ("lnl", "AxI"):      ["AxII", "Interpec"],
            ("lnl", "AxII"):     ["AxIII", "Infra"],
            ("lnl", "AxIII"):    ["Supra"],
            ("lnl", "IMC"):      ["Supra"],
            ("lnl", "Supra"):    [],
            ("lnl", "Infra"):    [],
            ("lnl", "Interpec"): ["AxIII"],
        }
        model = MolecularSubtypeUnilateral.binary(graph_dict=breast_graph)
    """

    def __init__(
        self,
        graph_dict: types.GraphDictType,
        named_params: Sequence[str] | None = None,
        uni_kwargs: dict[str, Any] | None = None,
        luminal_a_kwargs: dict[str, Any] | None = None,
        luminal_b_kwargs: dict[str, Any] | None = None,
        her2_pos_kwargs: dict[str, Any] | None = None,
        triple_neg_kwargs: dict[str, Any] | None = None,
        **_kwargs,
    ) -> None:
        """Initialize the molecular subtype model.

        The ``graph_dict`` defines the lymphatic drainage topology and is passed
        to all four :py:class:`~lymph.models.Unilateral` instances.

        Per-subtype keyword arguments (e.g. ``luminal_a_kwargs``) are merged on
        top of the shared ``uni_kwargs`` for each sub-model.
        """
        self._init_models(
            graph_dict=graph_dict,
            uni_kwargs=uni_kwargs,
            subtype_kwargs={
                "luminal_a": luminal_a_kwargs,
                "luminal_b": luminal_b_kwargs,
                "her2_pos": her2_pos_kwargs,
                "triple_neg": triple_neg_kwargs,
            },
        )

        children = {name: getattr(self, name) for name in SUBTYPES}
        diagnosis_times.Composite.__init__(
            self,
            distribution_children=children,
            is_distribution_leaf=False,
        )
        modalities.Composite.__init__(
            self,
            modality_children=children,
            is_modality_leaf=False,
        )

        if named_params is not None:
            self.named_params = named_params

    def _init_models(
        self,
        graph_dict: types.GraphDictType,
        uni_kwargs: dict[str, Any] | None = None,
        subtype_kwargs: dict[str, dict[str, Any] | None] | None = None,
    ) -> None:
        """Initialize the four unilateral sub-models."""
        uni_kwargs = uni_kwargs or {}
        subtype_kwargs = subtype_kwargs or {}

        for name in SUBTYPES:
            kw = uni_kwargs.copy()
            kw["graph_dict"] = graph_dict
            kw.update(subtype_kwargs.get(name) or {})
            setattr(self, name, models.Unilateral(**kw))

    @classmethod
    def binary(cls, *args, **kwargs) -> MolecularSubtypeUnilateral:
        """Initialize a binary (states: healthy/involved) model.

        Convenience method that sets ``allowed_states`` to ``[0, 1]``.
        """
        uni_kwargs = kwargs.pop("uni_kwargs", {})
        uni_kwargs["allowed_states"] = [0, 1]
        return cls(*args, uni_kwargs=uni_kwargs, **kwargs)

    @classmethod
    def trinary(cls, *args, **kwargs) -> MolecularSubtypeUnilateral:
        """Initialize a trinary (states: healthy/micro/macro) model.

        Convenience method that sets ``allowed_states`` to ``[0, 1, 2]``.
        """
        uni_kwargs = kwargs.pop("uni_kwargs", {})
        uni_kwargs["allowed_states"] = [0, 1, 2]
        return cls(*args, uni_kwargs=uni_kwargs, **kwargs)

    # ──────────────────────────────────────────────────────────────────────
    # Properties
    # ──────────────────────────────────────────────────────────────────────

    @property
    def is_trinary(self) -> bool:
        """Return whether the model uses trinary states."""
        values = [getattr(self, name).is_trinary for name in SUBTYPES]
        if len(set(values)) != 1:
            raise ValueError("All sub-models must have the same 'narity'.")
        return values[0]

    @property
    def is_binary(self) -> bool:
        """Return whether the model uses binary states."""
        values = [getattr(self, name).is_binary for name in SUBTYPES]
        if len(set(values)) != 1:
            raise ValueError("All sub-models must have the same 'narity'.")
        return values[0]

    # ──────────────────────────────────────────────────────────────────────
    # Parameter management
    # ──────────────────────────────────────────────────────────────────────

    def get_tumor_spread_params(
        self,
        as_dict: bool = True,
        as_flat: bool = True,
    ) -> types.ParamsType:
        """Return spread parameters from tumor to LNLs, keyed per subtype.

        Each subtype has its own set of tumor spread parameters because
        different molecular subtypes have different aggressiveness patterns.
        """
        params = {}
        for name in SUBTYPES:
            sub_model = getattr(self, name)
            params[name] = sub_model.get_tumor_spread_params(as_flat=as_flat)

        if as_flat or not as_dict:
            params = utils.flatten(params)

        return params if as_dict else params.values()

    def get_lnl_spread_params(
        self,
        as_dict: bool = True,
        as_flat: bool = True,
    ) -> types.ParamsType:
        """Return LNL-to-LNL spread parameters.

        These are shared across all subtypes (the anatomical drainage structure
        is the same), so only one set is returned (from ``luminal_a``).
        """
        params = self.luminal_a.get_lnl_spread_params(as_flat=as_flat)

        if as_flat or not as_dict:
            params = utils.flatten(params)

        return params if as_dict else params.values()

    def get_spread_params(
        self,
        as_dict: bool = True,
        as_flat: bool = True,
    ) -> types.ParamsType:
        """Return all spread parameters (tumor + LNL)."""
        params = self.get_tumor_spread_params(as_flat=False)
        params.update(self.get_lnl_spread_params(as_flat=as_flat))

        if as_flat or not as_dict:
            params = utils.flatten(params)

        return params if as_dict else params.values()

    def get_params(
        self,
        as_dict: bool = True,
        as_flat: bool = True,
    ) -> types.ParamsType:
        """Return all model parameters (spread + distributions)."""
        params = self.get_spread_params(as_flat=as_flat)
        params.update(self.get_distribution_params(as_flat=as_flat))

        if as_flat or not as_dict:
            params = utils.flatten(params)

        return params if as_dict else params.values()

    def set_tumor_spread_params(
        self, *args: float, **kwargs: float
    ) -> tuple[float]:
        """Set tumor-to-LNL spread parameters, per subtype.

        Keyword arguments can be prefixed with the subtype name to target a
        specific sub-model (e.g. ``luminal_a_TtoAxI_spread=0.3``). Unprefixed
        keywords are applied to all subtypes as defaults.

        After setting tumor spread params, LNL edges are synchronized from
        ``luminal_a`` to all other subtypes.
        """
        kwargs, global_kwargs = utils.unflatten_and_split(
            kwargs,
            expected_keys=list(SUBTYPES),
        )

        for name in SUBTYPES:
            sub_kwargs = global_kwargs.copy()
            sub_kwargs.update(kwargs.get(name, {}))
            sub_model = getattr(self, name)
            args = sub_model.set_tumor_spread_params(*args, **sub_kwargs)

        # Synchronize LNL edges from luminal_a to all others
        for name in SUBTYPES[1:]:
            utils.synchronize_params(
                get_from=self.luminal_a.graph.lnl_edges,
                set_to=getattr(self, name).graph.lnl_edges,
            )

        return args

    def set_lnl_spread_params(
        self, *args: float, **kwargs: float
    ) -> tuple[float]:
        """Set LNL-to-LNL spread parameters (shared across subtypes).

        Parameters are set on ``luminal_a`` first, then synchronized to the
        other subtypes.
        """
        args = self.luminal_a.set_lnl_spread_params(*args, **kwargs)

        # Synchronize to all other subtypes
        for name in SUBTYPES[1:]:
            utils.synchronize_params(
                get_from=self.luminal_a.graph.lnl_edges,
                set_to=getattr(self, name).graph.lnl_edges,
            )

        return args

    def set_spread_params(self, *args: float, **kwargs: float) -> tuple[float]:
        """Set all spread parameters (tumor + LNL)."""
        args = self.set_tumor_spread_params(*args, **kwargs)
        return self.set_lnl_spread_params(*args, **kwargs)

    def set_params(self, *args: float, **kwargs: float) -> tuple[float]:
        """Set all model parameters (spread + distributions)."""
        args = self.set_spread_params(*args, **kwargs)
        return self.set_distribution_params(*args, **kwargs)

    # ──────────────────────────────────────────────────────────────────────
    # Patient data
    # ──────────────────────────────────────────────────────────────────────

    def load_patient_data(
        self,
        patient_data: pd.DataFrame,
        side: str = "ipsi",
        mapping: callable | dict[int, Any] = utils.early_late_mapping,
    ) -> None:
        """Load patient data, splitting by molecular subtype.

        The ``patient_data`` DataFrame must contain a ``molecular_subtype``
        column (under ``("patient", "#")`` or ``("patient", "core")``).
        Patients are split into four groups and loaded into the corresponding
        sub-model.

        Valid subtype values in the data:

        - ``"luminal_a"``
        - ``"luminal_b"``
        - ``"her2_pos"``
        - ``"triple_neg"``
        """
        subtype_col = _get_subtype_column(patient_data)

        for name in SUBTYPES:
            mask = patient_data[subtype_col] == name
            sub_data = patient_data.loc[mask]

            if len(sub_data) == 0:
                logger.warning(
                    f"No patients found for subtype '{name}'. "
                    "The sub-model will have no data."
                )

            getattr(self, name).load_patient_data(
                patient_data=sub_data,
                side=side,
                mapping=mapping,
            )

    # ──────────────────────────────────────────────────────────────────────
    # Likelihood
    # ──────────────────────────────────────────────────────────────────────

    def _hmm_likelihood(
        self, log: bool = True, t_stage: str | None = None
    ) -> float:
        """Compute the HMM likelihood, summing across all subtypes."""
        llh = 0.0 if log else 1.0

        for name in SUBTYPES:
            sub_model = getattr(self, name)
            sub_llh = sub_model._hmm_likelihood(log=log, t_stage=t_stage)

            if log:
                llh += sub_llh
            else:
                llh *= sub_llh

        return llh

    def _bn_likelihood(
        self, log: bool = True, t_stage: str | None = None
    ) -> float:
        """Compute the BN likelihood, summing across all subtypes."""
        llh = 0.0 if log else 1.0

        for name in SUBTYPES:
            sub_model = getattr(self, name)
            sub_llh = sub_model._bn_likelihood(log=log, t_stage=t_stage)

            if log:
                llh += sub_llh
            else:
                llh *= sub_llh

        return llh

    def likelihood(
        self,
        given_params: types.ParamsType | None = None,
        log: bool = True,
        t_stage: str | None = None,
        mode: Literal["HMM", "BN"] = "HMM",
    ) -> float:
        """Compute the (log-)likelihood of the stored data given the model.

        Returns the log-likelihood if ``log`` is ``True``. The ``mode``
        parameter selects HMM or Bayesian Network computation.
        """
        try:
            utils.safe_set_params(self, given_params)
        except ValueError:
            return -np.inf if log else 0.0

        if mode == "HMM":
            return self._hmm_likelihood(log, t_stage)
        if mode == "BN":
            return self._bn_likelihood(log, t_stage)

        raise ValueError("Invalid mode. Must be either 'HMM' or 'BN'.")

    # ──────────────────────────────────────────────────────────────────────
    # State distribution, posterior, marginalization, and risk
    #
    # These delegate to the appropriate subtype's Unilateral model.
    # The caller must provide a ``subtype`` keyword argument.
    # ──────────────────────────────────────────────────────────────────────

    @select_subtype_model
    def state_dist(
        self, model: models.Unilateral, *args, **kwargs
    ) -> np.ndarray:
        """Compute the distribution over possible states for a given subtype.

        Must be called with ``subtype="luminal_a"`` (or another valid subtype).

        See :py:meth:`~lymph.models.Unilateral.state_dist` for more details.
        """
        return model.state_dist(*args, **kwargs)

    @select_subtype_model
    def posterior_state_dist(
        self, model: models.Unilateral, *args, **kwargs
    ) -> np.ndarray:
        """Compute posterior state distribution for a given subtype.

        Must be called with ``subtype="luminal_a"`` (or another valid subtype).

        See :py:meth:`~lymph.models.Unilateral.posterior_state_dist` for details.
        """
        return model.posterior_state_dist(*args, **kwargs)

    @select_subtype_model
    def marginalize(
        self, model: models.Unilateral, *args, **kwargs
    ) -> np.ndarray:
        """Marginalize state distribution over involvement patterns for a subtype.

        Must be called with ``subtype="luminal_a"`` (or another valid subtype).

        See :py:meth:`~lymph.models.Unilateral.marginalize` for more details.
        """
        return model.marginalize(*args, **kwargs)

    @select_subtype_model
    def risk(
        self, model: models.Unilateral, *args, **kwargs
    ) -> np.ndarray:
        """Compute risk of involvement for a given subtype.

        Must be called with ``subtype="luminal_a"`` (or another valid subtype).

        See :py:meth:`~lymph.models.Unilateral.risk` for more details.
        """
        return model.risk(*args, **kwargs)
