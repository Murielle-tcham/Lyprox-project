"""Defines a minimal model representing a dataset."""

import logging
import os
import time

import lydata.utils as lyutils
import pandas as pd
from django.db import models
from django.utils import timezone
from github import Repository
from lydata.loader import LyDataset
from lydata.validator import cast_dtypes

from lyprox import loggers
from lyprox.accounts.models import Institution
from lyprox.settings import ALL_LNLS, CUSTOM_MODALITIES, GITHUB_TOKEN, JOBLIB_MEMORY, LNLS
from lyprox.utils import cached_get_repo

logger = logging.getLogger(__name__)


def create_empty_modality_table(name: str, length: int) -> pd.DataFrame:
    """Create an empty, three-level header DataFrame for a modality."""
    columns = pd.MultiIndex.from_product([[name], ["ipsi", "contra"], ALL_LNLS])
    empty = pd.DataFrame([[None] * len(columns)] * length, columns=columns)
    empty[name, "core", "date"] = None
    return empty


def ensure_lnls_in_modalities(dataset: pd.DataFrame) -> pd.DataFrame:
    """Make sure every modality contains all LNLs."""
    dataset = dataset.copy()
    # Combine default modalities with custom modalities
    all_modalities = list(lyutils.get_default_modalities()) + list(CUSTOM_MODALITIES.keys())

    for modality in all_modalities:
        empty = create_empty_modality_table(modality, len(dataset))
        updated = empty

        if modality in dataset.columns:
            original = dataset[[modality]]
            updated = lyutils.update_and_expand(left=original, right=empty)

        dataset = dataset.drop(columns=modality, errors="ignore")
        dataset = dataset.join(updated)

    return dataset


@JOBLIB_MEMORY.cache
def cached_load_dataframe(
    year: int,
    institution: str,
    subsite: str,
    repo_name: str,
    ref: str,
) -> pd.DataFrame:
    """Load an enhanced dataset into a pandas DataFrame using a persistent cache."""
    lydataset = LyDataset(
        year=year,
        institution=institution,
        subsite=subsite,
        repo_name=repo_name,
        ref=ref,
    )
    df = lydataset.get_dataframe(use_github=True, token=GITHUB_TOKEN)
    df = ensure_lnls_in_modalities(df)
    df = cast_dtypes(df)
    logger.info(f"Loaded dataset {lydataset} into DataFrame ({df.shape=}).")
    return df


@JOBLIB_MEMORY.cache
def cached_load_uploaded_dataframe(file_path: str, file_mtime: float) -> pd.DataFrame:
    """Load an uploaded dataset into a pandas DataFrame using a persistent cache.

    The file modification time is used as part of the cache key to ensure
    the cache is invalidated when the file changes.
    """
    if file_path.endswith(".xlsx"):
        df = pd.read_excel(file_path, header=[0, 1, 2])
    else:
        df = pd.read_csv(file_path, header=[0, 1, 2])

    df = ensure_lnls_in_modalities(df)
    df = cast_dtypes(df)
    logger.info(f"Loaded uploaded dataset from {file_path} ({df.shape=}).")
    return df


class DatasetModel(loggers.ModelLoggerMixin, models.Model):
    """Minimal model representing a dataset.

    This is basically a Django representation of the `LyDataset` class.

    Its `DatasetModel.load_dataframe` method makes use of the function
    `cached_load_dataframe` to load the dataset into a pandas DataFrame.
    Note that this function uses `joblib` to cache the results of the function call
    in a persistent location given by the ``JOBLIB_CACHE_DIR`` setting.

    Datasets can be either sourced from GitHub repositories or uploaded by users.
    The ``is_uploaded`` field indicates the source type.
    """

    year: int = models.IntegerField()
    institution: Institution = models.ForeignKey(Institution, on_delete=models.CASCADE)
    subsite: str = models.CharField(max_length=100)
    repo_name: str = models.CharField(max_length=100, blank=True, default="")
    ref: str = models.CharField(max_length=100, blank=True, default="")
    is_private: bool = models.BooleanField(default=False)
    last_pushed: models.DateTimeField = models.DateTimeField(blank=True, null=True)
    last_saved: models.DateTimeField = models.DateTimeField(auto_now=True)

    # Fields for user-uploaded datasets
    uploaded_file = models.FileField(
        upload_to="datasets/",
        blank=True,
        null=True,
        help_text="User-uploaded CSV or Excel file",
    )
    uploaded_by = models.ForeignKey(
        "accounts.User",
        on_delete=models.SET_NULL,
        blank=True,
        null=True,
        related_name="uploaded_datasets",
        help_text="User who uploaded this dataset",
    )
    upload_date = models.DateTimeField(blank=True, null=True)
    is_uploaded: bool = models.BooleanField(
        default=False,
        help_text="True if this dataset was uploaded by a user, False if from GitHub",
    )

    class Meta:
        """Meta options for the `DatasetModel`."""

        unique_together = ("year", "institution", "subsite", "is_uploaded")

    def save(self, *args, **kwargs) -> None:
        """Update fields based on the data source (GitHub or upload)."""
        if self.is_uploaded:
            # For uploaded datasets, set upload_date if not already set
            if self.upload_date is None:
                self.upload_date = timezone.now()
            # Uploaded datasets visible to all logged-in users
            self.is_private = False
        else:
            # For GitHub datasets, fetch repo info
            repo = self.get_repo()
            self.is_private = repo.private
            self.last_pushed = repo.pushed_at
        return super().save(*args, **kwargs)

    @property
    def name(self) -> str:
        """Return the name of the dataset."""
        return f"{self.year}-{self.institution.shortname.lower()}-{self.subsite}"

    def __str__(self):
        """Return the name of the dataset."""
        return self.name

    def get_repo(self) -> Repository:
        """Return the GitHub repository object."""
        return cached_get_repo(repo_id=self.repo_name)

    def get_kwargs(self) -> dict[str, int | str]:
        """Assemble ``kwargs`` from this model's field.

        These will both be used to call the `cached_load_dataframe` function as well
        as initialize a `LyDataset` object.
        """
        return {
            "year": self.year,
            "institution": self.institution.shortname.lower(),
            "subsite": self.subsite,
            "repo_name": self.repo_name,
            "ref": self.ref,
        }

    def get_lydataset(self) -> LyDataset:
        """Create a `LyDataset` from this model."""
        return LyDataset(**self.get_kwargs())

    def load_dataframe(self) -> pd.DataFrame:
        """Load the underlying table.

        For GitHub datasets, this calls the `cached_load_dataframe` function.
        For uploaded datasets, this loads from the uploaded file.
        """
        start_time = time.perf_counter()

        if self.is_uploaded and self.uploaded_file:
            table = self._load_uploaded_dataframe()
            source = "uploaded file"
        else:
            table = self._load_github_dataframe()
            source = "GitHub"

        elapsed_time = time.perf_counter() - start_time
        logger.info(f"Fetched dataset {self} in {elapsed_time:.2f}s from {source}.")
        return table

    def _load_uploaded_dataframe(self) -> pd.DataFrame:
        """Load dataframe from an uploaded file with caching."""
        file_path = self.uploaded_file.path
        file_mtime = os.path.getmtime(file_path)

        is_in_cache = cached_load_uploaded_dataframe.check_call_in_cache(
            file_path=file_path, file_mtime=file_mtime
        )
        if is_in_cache:
            logger.debug(f"Loading uploaded dataset {self} from cache.")

        return cached_load_uploaded_dataframe(file_path=file_path, file_mtime=file_mtime)

    def _load_github_dataframe(self) -> pd.DataFrame:
        """Load dataframe from GitHub with caching."""
        kwargs = self.get_kwargs()
        is_in_cache = cached_load_dataframe.check_call_in_cache(**kwargs)

        if is_in_cache:
            logger.debug(f"Loading GitHub dataset {self} from cache.")

        return cached_load_dataframe(**kwargs)
