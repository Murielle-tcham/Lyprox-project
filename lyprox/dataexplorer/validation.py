"""Validation utilities for uploaded datasets."""

import logging
from io import BytesIO

import lydata.utils as lyutils
import pandas as pd
from lydata.validator import cast_dtypes, is_valid

from lyprox.settings import CUSTOM_MODALITIES

logger = logging.getLogger(__name__)


class DatasetValidationError(Exception):
    """Raised when dataset validation fails."""

    pass


def validate_column_structure(df: pd.DataFrame) -> list[str]:
    """Validate that the DataFrame has the required 3-level MultiIndex columns.

    Returns:
        List of error messages (empty if valid).
    """
    errors = []

    # Check column levels
    if df.columns.nlevels != 3:
        errors.append(f"Expected 3-level column index, got {df.columns.nlevels}")
        return errors

    # Check required top-level columns
    top_level = df.columns.get_level_values(0).unique().tolist()
    required_top = ["patient", "tumor"]
    for req in required_top:
        if req not in top_level:
            errors.append(f"Missing required top-level column: '{req}'")

    # Check patient/core fields
    if "patient" in top_level:
        try:
            patient_cols = df["patient"].columns.get_level_values(0).unique().tolist()
            if "core" not in patient_cols:
                errors.append("Missing 'core' sublevel in 'patient' column")
            else:
                required_patient_core = ["id", "institution", "sex", "age"]
                patient_core_cols = df["patient", "core"].columns.tolist()
                for req in required_patient_core:
                    if req not in patient_core_cols:
                        errors.append(f"Missing required patient/core field: '{req}'")
        except KeyError:
            errors.append("Could not access patient columns")

    # Check tumor/core fields
    if "tumor" in top_level:
        try:
            tumor_cols = df["tumor"].columns.get_level_values(0).unique().tolist()
            if "core" not in tumor_cols:
                errors.append("Missing 'core' sublevel in 'tumor' column")
            else:
                required_tumor_core = ["subsite", "t_stage"]
                tumor_core_cols = df["tumor", "core"].columns.tolist()
                for req in required_tumor_core:
                    if req not in tumor_core_cols:
                        errors.append(f"Missing required tumor/core field: '{req}'")
        except KeyError:
            errors.append("Could not access tumor columns")

    return errors


def validate_modality_structure(df: pd.DataFrame) -> list[str]:
    """Validate modality columns have correct structure.

    Returns:
        List of error messages (empty if valid).
    """
    errors = []
    # Combine default modalities from lydata with custom modalities
    valid_modalities = list(lyutils.get_default_modalities().keys()) + list(CUSTOM_MODALITIES.keys())
    top_level = df.columns.get_level_values(0).unique().tolist()

    for col in top_level:
        if col in valid_modalities:
            try:
                mod_cols = df[col].columns.get_level_values(0).unique().tolist()
                has_ipsi_or_contra = "ipsi" in mod_cols or "contra" in mod_cols
                if not has_ipsi_or_contra:
                    errors.append(
                        f"Modality '{col}' must have 'ipsi' and/or 'contra' sublevel"
                    )
            except KeyError:
                errors.append(f"Could not access modality '{col}' columns")

    # Check that at least one modality is present
    modalities_present = [col for col in top_level if col in valid_modalities]
    if not modalities_present:
        errors.append(
            f"At least one modality must be present. "
            f"Valid modalities: {', '.join(valid_modalities)}"
        )

    return errors


def validate_uploaded_file(file_obj) -> tuple[pd.DataFrame | None, list[str]]:
    """Validate an uploaded file and return the DataFrame if valid.

    Args:
        file_obj: Django UploadedFile or file-like object.

    Returns:
        Tuple of (DataFrame or None, list of error messages).
    """
    errors = []
    df = None

    # Get file name
    file_name = getattr(file_obj, "name", "").lower()

    # Read file content into memory for pandas
    try:
        file_content = file_obj.read()
        file_obj.seek(0)  # Reset for potential re-reading
    except Exception as e:
        errors.append(f"Failed to read file: {str(e)}")
        return None, errors

    # Determine file type and load
    try:
        if file_name.endswith(".xlsx"):
            df = pd.read_excel(BytesIO(file_content), header=[0, 1, 2])
        elif file_name.endswith(".csv"):
            df = pd.read_csv(BytesIO(file_content), header=[0, 1, 2])
        else:
            errors.append("Unsupported file format. Please upload CSV or XLSX.")
            return None, errors
    except Exception as e:
        errors.append(f"Failed to parse file: {str(e)}")
        return None, errors

    # Check if dataframe is empty
    if df.empty:
        errors.append("The uploaded file contains no data.")
        return None, errors

    # Validate structure
    structure_errors = validate_column_structure(df)
    errors.extend(structure_errors)

    modality_errors = validate_modality_structure(df)
    errors.extend(modality_errors)

    if errors:
        return None, errors

    # Try to cast dtypes
    try:
        df = cast_dtypes(df, fail_on_error=False)
    except Exception as e:
        logger.warning(f"Data type casting warning: {str(e)}")
        # Don't fail on casting warnings, just log them

    # Validate individual records against lydata schema
    try:
        is_valid(df, fail_on_error=True)
    except ValueError as e:
        errors.append(f"Schema validation error: {str(e)}")
    except Exception as e:
        # Log but don't fail on unexpected validation errors
        logger.warning(f"Unexpected validation warning: {str(e)}")

    return df, errors


def extract_dataset_metadata(df: pd.DataFrame) -> dict:
    """Extract metadata from a validated DataFrame.

    Args:
        df: Validated pandas DataFrame.

    Returns:
        Dictionary with metadata about the dataset.
    """
    try:
        institutions = df["patient", "core", "institution"].dropna().unique()
    except KeyError:
        institutions = []

    try:
        subsites = df["tumor", "core", "subsite"].dropna().unique()
    except KeyError:
        subsites = []

    return {
        "num_patients": len(df),
        "institutions": list(institutions),
        "subsites": list(subsites),
    }
