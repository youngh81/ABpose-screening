"""Feature selection for lightweight surface patch descriptors."""

from __future__ import annotations


SELECTED_PATCH_FEATURES = {
    "cdr_patch_aromatic_fraction",
    "cdr_patch_positive_fraction",
    "cdr_patch_negative_fraction",
    "cdr_patch_sphericity",
    "epitope_patch_density",
    "epitope_patch_radius_gyration_log",
    "h3_patch_hydrophobic_fraction",
    "patch_charge_complementarity_proxy",
    "neg_patch_charge_repulsion_proxy",
    "neg_patch_chem_descriptor_l2",
    "patch_chem_descriptor_cosine",
    "patch_polar_atom_match",
}


def is_surface_patch_feature(feature: str) -> bool:
    return feature.startswith(("cdr_patch_", "epitope_patch_", "h3_patch_", "patch_", "neg_patch_"))


def selected_patch_feature_list(features: list[str]) -> list[str]:
    return [feature for feature in features if not is_surface_patch_feature(feature) or feature in SELECTED_PATCH_FEATURES]
