"""Color maps shared by the paper's quantitative image panels."""

from matplotlib.colors import LinearSegmentedColormap


SIGNED_RESIDUAL_WHITE_ZERO_CMAP = LinearSegmentedColormap.from_list(
    "zenreg_signed_residual_cb",
    ["#0072B2", "#F7F7F7", "#E69F00"],
)

SIGNED_RESIDUAL_CMAP = LinearSegmentedColormap.from_list(
    "zenreg_signed_residual_gray_zero",
    ["#0072B2", "#A0A0A0", "#F0E442"],
)
