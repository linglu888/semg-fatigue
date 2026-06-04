"""Shared figure export settings."""

FIGURE_DPI = 1000


def plotly_image_scale(dpi: int = FIGURE_DPI, base_dpi: float = 96.0) -> int:
    """Plotly write_image scale factor for target DPI (default screen ~96 DPI)."""
    return max(1, int((dpi + base_dpi - 1) // base_dpi))
