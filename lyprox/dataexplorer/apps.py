"""Code that Django needs to register and load the app.

Beyond some bookkeeping, the `DataExplorerConfig` has a class attribute `add_to_navbar`
that is set to ``True`` and tells the `lyprox.context_processors.navbar_apps` context
processor to add an entry to the main navigation bar for this app.
"""

from django.apps import AppConfig


def _patched_lnl_cmp(left: str, right: str) -> int:
    """Compare two LNLs - handles both Roman numerals and custom LNL names.

    This is a patched version that catches InvalidRomanNumeralError for custom LNLs
    like IMC, Rotter, rmq, intra, retropectoral (breast cancer specific).
    """
    try:
        import lydata.utils as lyutils
        left_value = lyutils._get_numeral_with_sub_value(left)
        right_value = lyutils._get_numeral_with_sub_value(right)
        return (left_value > right_value) - (left_value < right_value)
    except (ValueError, Exception):
        # For non-Roman numeral LNLs, use alphabetical comparison
        if "id" in left:
            return -1
        if "id" in right:
            return 1
        return (left > right) - (left < right)


class DataExplorerConfig(AppConfig):
    """Configuration for the dataexplorer app."""

    default_auto_field = "django.db.models.BigAutoField"
    name = "lyprox.dataexplorer"
    add_to_navbar = True
    """Tell the navbar context processor to add an entry for this app."""

    def ready(self):
        """Monkey-patch lydata to handle custom (non-Roman numeral) LNL names."""
        import lydata.utils as lyutils
        lyutils._lnl_cmp = _patched_lnl_cmp
