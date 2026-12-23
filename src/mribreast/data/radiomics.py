"""Feature group ``radiomics_pooled``: pooled PyRadiomics features per study (docs/radiomics.md).

Written by ``python -m mribreast prepare-data radiomics`` (:mod:`mribreast.prepare.radiomics`). Reading the file needs
no optional dependency. Values are unscaled: imputation and standardisation belong inside the training folds.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from mribreast.data.pooled_features import read_pooled_features

RADIOMICS_PREFIX = "radiomics_"
TEXTURE_CLASSES = ("firstorder", "glcm", "glrlm", "glszm", "gldm", "ngtdm")
#: radiomics_shape_<Feature> (once per study) and radiomics_<phase>_<class>_<Feature>
RADIOMICS_COLUMN = re.compile(r"radiomics_(?:shape|(?:pre|early|late|enh)_(?:" + "|".join(TEXTURE_CLASSES)
                              + r"))_(?:[A-Z][A-Za-z0-9]*|[0-9]+Percentile)")


class RadiomicsFeaturesError(ValueError):
    pass


def load_pooled_radiomics(path: str | Path) -> pd.DataFrame:
    """One row per study: ``patient_id, study_id, collection`` + ``radiomics_*`` floats (NaN = undefined for this
    lesion; impute fold-locally). Raises on duplicate studies, unexpected columns and non-numeric or infinite values."""
    return read_pooled_features(path, RADIOMICS_COLUMN, RadiomicsFeaturesError, allow_missing=True)


__all__ = ["RADIOMICS_COLUMN", "RADIOMICS_PREFIX", "TEXTURE_CLASSES", "RadiomicsFeaturesError", "load_pooled_radiomics"]
