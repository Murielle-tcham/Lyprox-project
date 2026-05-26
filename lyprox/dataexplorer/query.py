"""Querying and generating statistics from the table of patients.

In this module, we define the classes and methods to filter and query the table, as
well as compute statistics from a queried/filtered patient table to be displayed on the
main dashboard of LyProX.

In the `views`, the `execute_query` function is called with the cleaned data from the
`DataexplorerForm`. This `execute_query` function then creates a combined query using
the fancy `lydata.accessor.C` objects from `lydata`_. These classes allow arbitrary
combinations of deferred queries to be created and only later be executed.

After executing the query, the filtered dataset is used to compute `Statistics` using
the `from_table` classmethod. This `pydantic.BaseModel` has similar fields to the
`DataexplorerForm` and is used to display the aggregated information of the filtered
patient table in the dashboard.

.. _lydata: https://lydata.readthedocs.io/stable/
"""

import logging
import time
from collections.abc import Callable, Sequence
from typing import Annotated, Any, Literal, TypeVar

import lydata  # noqa: F401
import lydata.schema as lyschema
import lydata.utils as lyutils
import lydata.validator as lyvalidator
import pandas as pd
from django.db.models import QuerySet
from lydata import C, LyDataFrame
from lydata.augmentor import combine_and_augment_levels
from lydata.querier import CanExecute, NoneQ
from pydantic import AfterValidator, BaseModel, computed_field, create_model

from lyprox.dataexplorer.models import DatasetModel
from lyprox.dataexplorer.subsites import Subsites
from lyprox.dataexplorer.utils import get_nested_fields
from lyprox.settings import (
    ALL_LNLS,
    CUSTOM_MODALITIES,
    LNLS,
    BreastSubtypes,
    Laterality,
    MenopauseStatus,
)

logger = logging.getLogger(__name__)


def assemble_selected_modalities(names: list[str]) -> dict[str, lyutils.ModalityConfig]:
    """Turn a list of modality names into a dictionary of modality configurations.

    Combines default modalities from lydata with custom modalities from settings.
    """
    result = {}
    # Add default modalities from lydata
    for name, modality_config in lyutils.get_default_modalities().items():
        if name in names:
            result[name] = modality_config
    # Add custom modalities from settings
    for name, config in CUSTOM_MODALITIES.items():
        if name in names:
            result[name] = lyutils.ModalityConfig(spec=config["spec"], sens=config["sens"])
    return result


def get_risk_factor_query(cleaned_form: dict[str, Any]) -> CanExecute:
    """Create a query for the risk factors based on the cleaned form data."""
    risk_factor_query = C("t_stage").isin(cleaned_form["t_stage"])
    risk_factor_query &= C("subsite").isin(cleaned_form["subsite"])

    # ORL-specific boolean filters
    for short_names in ["smoke", "hpv", "surgery", "midext", "central"]:
        if cleaned_form.get(short_names) is not None:
            risk_factor_query &= C(short_names) == cleaned_form[short_names]

    if (is_n_plus := cleaned_form.get("is_n_plus")) is not None:
        risk_factor_query &= C("n_stage") > 0 if is_n_plus else C("n_stage") == 0

    # Breast cancer specific filters are applied separately using pandas
    # (see apply_breast_cancer_filters function) because lydata's C() querier
    # doesn't recognize custom column names.

    logger.debug(f"Query for risk factors: {risk_factor_query}")
    return risk_factor_query


def get_lnl_query(cleaned_form: dict[str, Any]) -> CanExecute:
    """Create a query for the LNLs based on the cleaned form data."""
    lnl_query = NoneQ()
    method = cleaned_form["modality_combine"]

    for side in ["ipsi", "contra"]:
        for lnl in ALL_LNLS:
            field = f"{side}_{lnl}"

            # Check if the field exists in the form
            if field in cleaned_form and cleaned_form[field] is not None:
                lnl_query &= C(method, side, lnl) == cleaned_form[field]

    logger.debug(f"Query for LNLs: {lnl_query}")
    return lnl_query


def apply_breast_cancer_filters(
    table: pd.DataFrame,
    cleaned_form: dict[str, Any]
) -> pd.DataFrame:
    """Apply breast cancer specific filters using pandas.

    This function filters the DataFrame for columns that lydata's C() querier
    doesn't recognize. It's called after the main lydata query.
    """
    if len(table) == 0:
        return table

    mask = pd.Series([True] * len(table), index=table.index)

    # Column mappings: form field -> (level0, level1, level2) in DataFrame
    column_mappings = {
        "subtype": ("tumor", "core", "subtype"),
        "laterality": ("tumor", "core", "later"),
        "menopause": ("patient", "core", "menop"),
    }

    # Multi-choice filters (subtype, laterality, menopause)
    for field_name, col_path in column_mappings.items():
        if field_name in cleaned_form and cleaned_form[field_name]:
            if col_path in table.columns:
                selected_values = cleaned_form[field_name]
                # Only filter if not all options are selected
                mask &= table[col_path].isin(selected_values)

    # Boolean filters mapping: form field -> (level0, level1, level2)
    # Note: ER, PgR, and HER2 status are scoring values (not booleans),
    # so they are not included as filters here.
    boolean_mappings = {
        "neoadjuvant": ("patient", "core", "neoadjuvant"),  # Fixed: under patient, not tumor
        "multifocal": ("tumor", "core", "multifocal"),
    }

    for field_name, col_path in boolean_mappings.items():
        filter_value = cleaned_form.get(field_name)
        if filter_value is not None and col_path in table.columns:
            # Convert boolean filter value to match string data in CSV ("yes"/"no")
            if filter_value is True:
                csv_value = "yes"
            elif filter_value is False:
                csv_value = "no"
            else:
                continue
            mask &= table[col_path].str.lower() == csv_value

    filtered_table = table[mask]
    logger.debug(f"Breast cancer filters applied: {len(table)} -> {len(filtered_table)} rows")
    return filtered_table


def join_dataset_tables(datasets: QuerySet | Sequence[DatasetModel]) -> pd.DataFrame:
    """Join the tables of the selected datasets into a single table.

    This iterates through the datasets and loads their respective `pd.DataFrame` tables.
    It also adds a column ``["dataset", "core", "name"]`` to the table to keep track of
    which dataset a row belongs to. Finally, it concatenates all tables into a single
    table and returns it.

    In case the ``datasets`` are empty, a likewise empty table is created with all the
    columns necessary to create a `Statistics` object. These columns are in turn
    constructed from the schema of the `lydata.validator` module.
    """
    tables = []
    for dataset in datasets:
        table = dataset.load_dataframe()
        table["dataset", "core", "name"] = dataset.name
        tables.append(table)

    if len(tables) == 0:
        modalities = list(lyutils.get_default_modalities().keys()) + list(CUSTOM_MODALITIES.keys())
        modalities += ["max_llh", "rank"]
        schema = lyschema.create_full_record_model(modalities=modalities)
        nested_field_info = get_nested_fields(schema)
        columns = lyvalidator.flatten(nested_field_info)
        empty_table = pd.DataFrame(columns=columns)
        empty_table["dataset", "core", "name"] = []
        return empty_table

    return pd.concat(tables, ignore_index=True)


def execute_query(cleaned_form_data: dict[str, Any]) -> pd.DataFrame:
    """Execute the query defined by the `DataexplorerForm`.

    After validating a `DataexplorerForm` by calling ``form.is_valid()``, the cleaned
    data is accessible as the attribute ``form.cleaned_data``. The returned dictionary
    should be passed to this function as the ``cleaned_form_data`` argument.

    Based on
    this cleaned form data, the involvement data from different modalities is combined
    using the `lydata`_ accessor method `lydata.accessor.LyDataAccessor.combine`. Then,
    a query is created using the `lydata.accessor.C` objects and executed on the
    dataset using the `lydata.accessor.LyDataAccessor.query` method. The resulting
    filtered dataset is returned.

    .. _lydata: https://lydata.readthedocs.io/stable/
    """
    start_time = time.perf_counter()
    method = cleaned_form_data["modality_combine"]
    joined_table = join_dataset_tables(cleaned_form_data["datasets"])

    if len(joined_table) == 0:
        return joined_table

    assembled_modalities = assemble_selected_modalities(cleaned_form_data["modalities"])
    combined_inv_subtable = combine_and_augment_levels(
        diagnoses=[joined_table[mod] for mod in assembled_modalities.keys()],
        specificities=[mod.spec for mod in assembled_modalities.values()],
        sensitivities=[mod.sens for mod in assembled_modalities.values()],
        method=method,
    )
    combined_inv_table = pd.concat({method: combined_inv_subtable}, axis="columns")
    combined_inv_table.index = joined_table.index

    # Drop existing method columns to avoid duplicates (some datasets may already have them)
    if method in joined_table.columns:
        joined_table = joined_table.drop(columns=method)

    combined_table: LyDataFrame = pd.concat(
        [joined_table, combined_inv_table],
        axis="columns",
    )


# What we add on the code to resolve the mistake with the dataset representation on the webside
    risk_query = get_risk_factor_query(cleaned_form_data)
    lnl_query = get_lnl_query(cleaned_form_data)

    # Only combine queries if lnl_query is not NoneQ to avoid DataFrame/Series mismatch
    if isinstance(lnl_query, NoneQ):
        query = risk_query
    else:
        query = risk_query & lnl_query

    queried_table = combined_table.ly.query(query)

    # Apply breast cancer specific filters using pandas
    queried_table = apply_breast_cancer_filters(queried_table, cleaned_form_data)

    end_time = time.perf_counter()

    logger.info(f"Query executed in {end_time - start_time:.2f} seconds.")
    logger.info(f"{len(queried_table)} patients remain in queried dataset.")

    return queried_table


def convert_numpy_to_python(value: Any) -> Any:
    """Convert numpy types to Python types for JSON serialization."""
    import numpy as np
    if pd.isna(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def safe_value_counts(column: pd.Series) -> dict[Any, int]:
    """Return the value counts of a column, including missing values as ``None``.

    >>> column = pd.Series(['a', 'b', 'c', np.nan, 'a', 'b', 'c', 'a', 'b', 'c'])
    >>> safe_value_counts(column)
    {'a': 3, 'b': 3, 'c': 3, None: 1}
    """
    result = {}

    for key, value in column.value_counts(dropna=False).to_dict().items():
        # Convert numpy types to Python types for JSON serialization
        key = convert_numpy_to_python(key)
        value = int(value)  # Ensure count is Python int
        result[key] = value

    return result


KT = TypeVar("KT")
EnsureKeysSignature = Callable[[dict[KT, int]], dict[KT, int]]


def make_ensure_keys_validator(keys: list[KT]) -> EnsureKeysSignature:
    """Create an `AfterValidator` to ensure all ``keys`` are present in the data.

    This creates a function that can be used with pydantic's `AfterValidator` to ensure
    that all ``keys`` are present in the validated data. pydantic first receives the
    value counts from the `safe_value_counts` function, validates it, and then calls the
    function created by this wrapper to ensure that all keys are present.
    """

    def ensure_keys(data: dict[KT, int]) -> dict[KT, int]:
        """Ensure all `keys` are present in the data."""
        initial = dict.fromkeys(keys, 0)
        initial.update(data)
        return initial

    return ensure_keys


NullableBoolCounts = Annotated[
    dict[Literal[True, False, None], int],
    AfterValidator(make_ensure_keys_validator([True, False, None])),
]
"""Keys may be ``True``, ``False``, or ``None``, while values are the counts of each."""
SexCounts = Annotated[
    dict[Literal["male", "female"], int],
    AfterValidator(make_ensure_keys_validator(keys=["male", "female"])),
]
"""Keys are ``male`` and ``female``, value are respective counts."""
TStageCounts = Annotated[
    dict[Literal[0, 1, 2, 3, 4], int],
    AfterValidator(make_ensure_keys_validator(keys=[0, 1, 2, 3, 4])),
]
"""Keys are the T-stages, values are the counts of each."""
SubsiteCounts = Annotated[
    dict[str, int],
    AfterValidator(make_ensure_keys_validator(keys=Subsites.all_values())),
]
"""Keys are the subsite ICD codes, values are the counts of each."""

# Breast Cancer Specific Statistics Types
SubtypeCounts = Annotated[
    dict[str, int],
    AfterValidator(make_ensure_keys_validator(keys=[c[0] for c in BreastSubtypes.choices])),
]
"""Keys are breast cancer subtypes, values are the counts of each."""

LateralityCounts = Annotated[
    dict[str, int],
    AfterValidator(make_ensure_keys_validator(keys=[c[0] for c in Laterality.choices])),
]
"""Keys are laterality (left/right), values are the counts of each."""

MenopauseCounts = Annotated[
    dict[str, int],
    AfterValidator(make_ensure_keys_validator(keys=[c[0] for c in MenopauseStatus.choices])),
]
"""Keys are menopausal status, values are the counts of each."""

# Receptor status counts - these are scoring values (e.g., Allred scores 0-8), not booleans
ReceptorStatusCounts = dict[Any, int]
"""Keys are receptor scoring values (integers or strings), values are the counts of each."""

T = TypeVar("T", bound="BaseStatistics")


class BaseStatistics(BaseModel):
    """Basic statistics to be computed and displayed on the dashboard.

    This defines the base class with counts of the basic patient and tumor information.
    It also defines the classmethod to compute the statistics from a dataset. In a
    dynamically created subclass of this one, the fields for every LNL ipsi- and
    contralaterally are added to the `Statistics` class.
    """

    datasets: dict[str, int]
    """How many patients are in each dataset."""
    sex: SexCounts
    """Number of male and female patients."""
    smoke: NullableBoolCounts
    """Number of patients who did or did not smoke."""
    hpv: NullableBoolCounts
    """Patients with or without HPV."""
    surgery: NullableBoolCounts
    """Number of patients that did or did not undergo surgery."""
    t_stage: TStageCounts
    """Counts of patients with different T-stages."""
    is_n_plus: NullableBoolCounts
    """Number of patients with or without N+ status."""
    subsite: SubsiteCounts
    """Number of patients with tumors in different subsites."""
    central: NullableBoolCounts
    """For how many patients was the tumor located centrally, for how many not?"""
    midext: NullableBoolCounts
    """Number of patients with or without tumors crossing the midline."""

    # Breast Cancer Specific Statistics
    subtype: SubtypeCounts
    """Molecular subtype counts (Luminal A, Luminal B, HER2+, Triple negative)."""
    laterality: LateralityCounts
    """Tumor laterality counts (left/right)."""
    menopause: MenopauseCounts
    """Menopausal status counts."""
    er_status: ReceptorStatusCounts
    """Estrogen receptor status counts (Allred scores 0-8)."""
    pgr_status: ReceptorStatusCounts
    """Progesterone receptor status counts (Allred scores 0-8)."""
    her2_status: ReceptorStatusCounts
    """HER2 status counts (scoring values)."""
    neoadjuvant: NullableBoolCounts
    """Neoadjuvant treatment counts."""
    multifocal: NullableBoolCounts
    """Multifocal tumor counts."""

    @computed_field
    @property
    def total(self) -> int:
        """Return the total number of patients in the dataset."""
        return sum(self.datasets.values())

    @classmethod
    def from_table(
        cls: type[T],
        table: pd.DataFrame,
        method: Literal["max_llh", "rank"] = "max_llh",
    ) -> T:
        """Compute statistics from a table of patients.

        This method computes e.g. how many patients in the queried table are
        HPV positive, or how many patients have a certain T-stage. The statistics are
        computed from the queried table and passed to the context of the
        `dataexplorer.views`. From there, the statistics can be displayed in the
        rendered HTML or JSON response.
        """
        start_time = time.perf_counter()

        stats = {}
        for name in cls.model_fields:
            # these fields deal with the LNLs
            if "ipsi" in name or "contra" in name:
                side, lnl = name.split("_")
                # Check if the column exists in the dataset
                if (method, side, lnl) in table.columns:
                    stats[name] = safe_value_counts(table[method, side, lnl])
                else:
                    #Missing column: return empty values
                    stats[name] = {True: 0, False: 0, None: 0}
                continue

            # key `datasets` is not a shorthand code provided by the `lydata` package
            if name == "datasets":
                stats[name] = safe_value_counts(table["dataset", "core", "name"])
                continue

            # key `is_n_plus` is not a shorthand code provided by the `lydata` package
            if name == "is_n_plus":
                try:
                    stats[name] = safe_value_counts(table.ly["n_stage"] > 0)
                except KeyError:
                    stats[name] = {True: 0, False: 0, None: 0}
                continue

            # Breast cancer specific field mappings using direct DataFrame column paths
            # These use (level0, level1, level2) tuples because lydata's accessor
            # doesn't recognize custom column names
            breast_cancer_column_paths = {
                "subtype": ("tumor", "core", "subtype"),
                "laterality": ("tumor", "core", "later"),
                "menopause": ("patient", "core", "menop"),
                "er_status": ("tumor", "core", "er"),
                "pgr_status": ("tumor", "core", "pgr"),
                "her2_status": ("tumor", "core", "neuihsc"),
                "neoadjuvant": ("patient", "core", "neoadjuvant"),  # Fixed: under patient, not tumor
                "multifocal": ("tumor", "core", "multifocal"),
            }

            # Handle breast cancer specific columns using direct DataFrame access
            if name in breast_cancer_column_paths:
                col_path = breast_cancer_column_paths[name]
                if col_path in table.columns:
                    # For neoadjuvant and multifocal, convert "yes"/"no" strings or 1/2 integers to True/False
                    if name in ["neoadjuvant", "multifocal"]:
                        column = table[col_path].copy()
                        # Map string values ("yes"/"no") or integer codes (2=yes, 1=no, 9=unknown) to booleans
                        column = column.map(lambda x: True if str(x).lower() in ("yes", "2")
                                           else (False if str(x).lower() in ("no", "1") else None))
                        stats[name] = safe_value_counts(column)
                    else:
                        stats[name] = safe_value_counts(table[col_path])
                else:
                    # Column doesn't exist - provide appropriate default
                    # Receptor status fields and multi-choice fields use empty dict
                    if name in ["subtype", "laterality", "menopause", "er_status", "pgr_status", "her2_status"]:
                        stats[name] = {}
                    else:
                        stats[name] = {True: 0, False: 0, None: 0}
                continue

            # Try to access the column using lydata accessor for standard fields
            try:
                stats[name] = safe_value_counts(table.ly[name])
            except KeyError:
                # Column doesn't exist in dataset (e.g., smoke, hpv for breast cancer)
                # Provide appropriate default based on field type
                stats[name] = {True: 0, False: 0, None: 0}

        end_time = time.perf_counter()
        logger.info(f"Statistics computed in {end_time - start_time:.2f} seconds.")
        logger.debug(f"Statistics: {stats}")
        return cls(**stats)


lnl_fields = {
    f"{side}_{lnl}": (NullableBoolCounts, ...)
    for side in ["ipsi", "contra"]
    for lnl in ALL_LNLS
}
"""LNL fields, dynamically created for unpacking in the `pydantic.create_model` call."""

Statistics = create_model(
    "Statistics",
    __base__=BaseStatistics,
    **lnl_fields,
)
"""
Statistics to be computed and displayed on the dashboard.

This class extends the `BaseStatistics` class by adding the dynamically created
fields for the LNLs. That way, I did not have to write them by hand.

The intended use is to first query a table of patients using the `execute_query`
function with the cleaned form data from the `DataexplorerForm`. Then, pass the queried
table to this class's `from_table` method to compute the statistics. Finally, pass the
computed statistics to the context of the `dataexplorer.views` to be displayed in
the rendered HTML or JSON response.

By design, this class's fields mirror the fields of the `DataexplorerForm` class. This
is obviously necessary, since any information data might be queried on is also
information that one can compute statistics on.
"""
