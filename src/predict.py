"""Serialise the designated churn pipeline and score customers (T5.1).

Purpose
-------
Phase 4 produced a *decision*: T3.5 tuned three learners on training-only CV,
T4.2 designated ``tuned_logistic_regression`` and selected its threshold on the
validation split, and T4.4 evaluated that model plus that threshold **once** on
the test split. This module turns that decision into something reusable: it
fits the designated configuration once on the training rows, recomputes
the threshold from the validation probabilities, and serialises the fitted
pipeline together with its decision rule so a later call can score a customer
row without re-deriving anything.

It answers one question -- *given a customer row, what is the churn probability
and the resulting contact decision?* -- and it deliberately answers nothing
else. No model is chosen here, no hyperparameter is searched, no feature is
selected, and no metric is optimised.

The artifact
------------
:func:`build_artifact` returns one dictionary (:data:`ARTIFACT_KEYS`) holding

* ``pipeline`` -- the fitted ``clean -> features -> preprocessor -> model``
  ``Pipeline`` (T2.4 wiring, T3.5 hyperparameters);
* ``threshold`` -- the F2-optimal cut **recomputed on the validation
  probabilities** by :func:`src.threshold.select_threshold`;
* ``model``/``family``/``params`` -- the designated candidate and its exact
  hyperparameters, read from the committed ``reports/tuning_results.csv``
  through :func:`src.tuning.selected_parameters`;
* ``trained_rows``, ``fingerprint``/``fingerprint_digest`` -- the training row
  count and the fitted preprocessing state
  (:func:`src.data.fitted_parameters_fingerprint`);
* ``validation_metrics`` -- the validation PR-AUC/ROC-AUC and the operating
  point's precision/recall/F1/F2 and counts, for the model card;
* ``created_with`` -- the interpreter and library versions.

:func:`save_artifact` writes that dict with ``joblib`` and a sibling
``churn_pipeline.json`` manifest of the human-readable fields (everything except
the pickled pipeline and the raw fingerprint).

Why the artifact is not committed
---------------------------------
``.gitignore`` ignores ``models/*`` as a pre-existing convention: trained
binaries are regenerated, never versioned. The versioned evidence is therefore
the *recipe* -- this module plus ``reports/model_card.md``, which records the
model family, hyperparameters, threshold, preprocessing digest, training size,
artifact SHA-256 and the one command that rebuilds it -- exactly the way
``reports/figures/`` is handled. A clone without ``models/`` is not broken: one
command recreates the artifact, and :func:`load_artifact` says so by name when
the file is missing.

Determinism, honestly
---------------------
The manifest and the model card are byte-identical on re-run: fixed key order,
``json.dumps(..., sort_keys=True, indent=2)``, six decimals in the card, ``\\n``
line endings, no timestamp and no absolute path. The **predictions** are
required to be identical across rebuilds, and ``tests/test_predict.py`` asserts
it. The **joblib bytes** are *not* claimed byte-identical: pickling the same
fitted objects usually reproduces the same bytes in one environment, but that is
an implementation detail of ``joblib``/``pickle``, not a promise this module
makes, so the artifact SHA-256 recorded in the card identifies *this* local file.

No test-set use
---------------
Nothing here calls ``get_splits``, ``load_raw``,
``load_or_create_split_indices``, ``split_frames_for_verification``,
``clean_splits`` or ``describe_splits``; ``tests/test_predict.py`` enforces that
on the source with an AST guard. Training rows arrive only through
:func:`src.preprocessing.load_clean_train_frame` and validation rows only
through :func:`src.modeling.load_validation_frame`, both inside
:func:`build_artifact`. The scoring path (:func:`predict_churn`,
:func:`predict_proba`) touches no frame loader at all: it scores the rows a
caller hands it.

No frozen statistics
--------------------
No score, threshold or prevalence is stored in this module: the threshold is
recomputed on every build and the card's numbers come from the artifact. The
only module-level constants are names, paths, the artifact schema, a documented
illustrative sample row and an integer format version. Nothing at import time
reads or measures data, and the import-time assertions are structural. Measured
values live in ``reports/model_card.md`` and are pinned by
``tests/test_predict.py``.

Standing limitation
-------------------
Retrospective classification on a cross-sectional snapshot: the dataset has no
signup, snapshot or churn date, so no column is verified to be recorded before
the churn event: the availability audit in ``reports/eda.md`` sections 7.2 and 9.1
registers eight T2.3 hypotheses and verifies none of them, and
:func:`availability_hypotheses` counts that total from :mod:`src.features` rather
than typing it into the card.
A serialised model is a **reproducible artifact, not a deployment claim**: it
scores a row of this schema on the same probability scale it was fitted on, and
no number it produces is a forecast of future churn or evidence that the model
transfers to another period, population or campaign budget.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.data import (
    FEATURE_COLUMNS,
    DataCleaningError,
    clean_inference_frame,
    fitted_parameters_fingerprint,
)
from src.evaluation import TUNED_MODELS, TUNED_PREFIX, validation_predictions
from src.features import ADMITTED_FEATURES, REJECTED_FEATURES
from src.modeling import load_validation_frame
from src.preprocessing import (
    fit_model_pipeline,
    load_clean_train_frame,
    training_features_and_target,
)
from src.reporting import (
    REPORT_DECIMALS,
    fixed as _fixed,
    md_cell as _md_cell,
    md_table as _md_table,
)
from src.split import PROJECT_ROOT
from src.threshold import DEFAULT_TUNING_PATH, designate_candidate, select_threshold
from src.tuning import build_estimator, selected_parameters

# --------------------------------------------------------------------------- #
# Protocol constants (names, paths and schema -- never measured values)
# --------------------------------------------------------------------------- #

#: Artifact format version. Bumped when :data:`ARTIFACT_KEYS` changes shape.
FORMAT_VERSION: int = 1

#: Where :func:`save_artifact` / :func:`load_artifact` default to. Git-ignored:
#: the file is a regenerated binary, the recipe is what is committed.
DEFAULT_MODEL_PATH: Path = PROJECT_ROOT / "models" / "churn_pipeline.joblib"

#: Filename of the human-readable manifest written next to the artifact.
DEFAULT_MANIFEST_NAME: str = "churn_pipeline.json"

#: Where :func:`write_model_card` writes the versioned model card.
DEFAULT_MODEL_CARD_PATH: Path = PROJECT_ROOT / "reports" / "model_card.md"

#: The single command that rebuilds the artifact, its manifest and the card.
REBUILD_COMMAND: str = ".venv/bin/python -m src.predict build"

#: Usage text, printed for an unknown or missing subcommand.
USAGE: str = (
    "usage: python -m src.predict <command>\n"
    "\n"
    "  build     fit the designated pipeline, save models/churn_pipeline.joblib\n"
    "            and models/churn_pipeline.json, write reports/model_card.md\n"
    "  --sample  score the documented illustrative sample row and print the\n"
    "            churn probability and the contact decision\n"
)

#: Every key of the serialised artifact, in construction order.
ARTIFACT_KEYS: tuple[str, ...] = (
    "format_version",
    "model",
    "family",
    "params",
    "threshold",
    "objective",
    "objective_value",
    "beta",
    "trained_rows",
    "n_validation_rows",
    "validation_prevalence",
    "validation_metrics",
    "fingerprint",
    "fingerprint_digest",
    "created_with",
    "pipeline",
)

#: Keys copied into the sibling JSON manifest: everything human-readable, i.e.
#: the schema minus the pickled pipeline and the raw (tuple-of-arrays) fingerprint
#: -- the fingerprint is summarised there by its digest.
MANIFEST_KEYS: tuple[str, ...] = tuple(
    key for key in ARTIFACT_KEYS if key not in ("pipeline", "fingerprint")
)

#: Keys of :attr:`ARTIFACT_KEYS`'s ``validation_metrics`` block.
VALIDATION_METRIC_KEYS: tuple[str, ...] = (
    "n_eval_rows",
    "prevalence",
    "threshold",
    "pr_auc",
    "roc_auc",
    "precision",
    "recall",
    "f1",
    "f2",
    "flagged",
    "flagged_share",
)

#: Columns returned by :func:`predict_churn`, in output order.
PREDICTION_COLUMNS: tuple[str, ...] = (
    "churn_probability",
    "churn_prediction",
    "threshold",
)

#: A documented, **illustrative** input row covering exactly the 19 model
#: features. It is a synthetic example chosen to exercise every feature group
#: (a month-to-month, fibre-optic, electronic-check customer with short tenure),
#: not a customer taken from any split, so no measured value is embedded here.
SAMPLE_ROW: dict[str, object] = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "Yes",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.0,
    "TotalCharges": 170.0,
}

# --------------------------------------------------------------------------- #
# Structural import-time assertions (schema, names, paths only)
# --------------------------------------------------------------------------- #

assert FORMAT_VERSION >= 1, "the artifact format is versioned"
assert DEFAULT_MODEL_PATH.suffix == ".joblib"
assert DEFAULT_MANIFEST_NAME.endswith(".json") and "/" not in DEFAULT_MANIFEST_NAME
assert DEFAULT_MODEL_CARD_PATH.suffix == ".md"
assert REBUILD_COMMAND.endswith(" build")
assert isinstance(REPORT_DECIMALS, int) and REPORT_DECIMALS > 0
assert len(ARTIFACT_KEYS) == len(set(ARTIFACT_KEYS)), "ARTIFACT_KEYS repeats a key"
assert "pipeline" in ARTIFACT_KEYS and "threshold" in ARTIFACT_KEYS
assert set(MANIFEST_KEYS) < set(ARTIFACT_KEYS), "the manifest is a strict subset"
assert "validation_metrics" in ARTIFACT_KEYS, "the metrics block is in the artifact"
assert len(VALIDATION_METRIC_KEYS) == len(set(VALIDATION_METRIC_KEYS)), (
    "VALIDATION_METRIC_KEYS repeats a key"
)
assert tuple(PREDICTION_COLUMNS) == PREDICTION_COLUMNS
assert len(set(PREDICTION_COLUMNS)) == len(PREDICTION_COLUMNS)
assert set(SAMPLE_ROW) == set(FEATURE_COLUMNS), (
    "the documented sample row must cover exactly the 19 model features"
)


class PredictionError(ValueError):
    """Raised when a prediction request or a stored artifact is unusable."""


# --------------------------------------------------------------------------- #
# Small deterministic helpers
# --------------------------------------------------------------------------- #


def _fingerprint_digest(fingerprint: dict[str, object]) -> str:
    """Return a stable SHA-256 over a fitted-parameter fingerprint.

    Same construction as :func:`src.data._fingerprint_digest` (sorted keys, tuples
    serialised with ``default=str``), so equal fingerprints always share a digest
    and a changed category level, mean or scale changes it. It is a compact label
    for the card and the manifest, never a stored expectation.
    """
    payload = json.dumps(fingerprint, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _json_text(payload: object) -> str:
    """Serialise ``payload`` deterministically (sorted keys, 2-space indent, LF)."""
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def _format_value(value: object) -> str:
    """Render one hyperparameter value stably (``None`` -> ``"None"``)."""
    if value is None:
        return "None"
    if isinstance(value, str):
        return value
    return str(value)


def _params_text(params: dict[str, object]) -> str:
    """Render hyperparameters as ``C=0.01|class_weight=balanced`` in dict order."""
    return "|".join(f"{key}={_format_value(value)}" for key, value in params.items())


def _versions() -> dict[str, str]:
    """Return the interpreter and library versions the artifact was built with."""
    return {
        "python": platform.python_version(),
        "scikit-learn": str(sklearn.__version__),
        "pandas": str(pd.__version__),
        "numpy": str(np.__version__),
        "joblib": str(joblib.__version__),
    }


def manifest_path(path: Path | str = DEFAULT_MODEL_PATH) -> Path:
    """Return the manifest path written next to an artifact path."""
    return Path(path).with_name(DEFAULT_MANIFEST_NAME)


def artifact_digest(path: Path | str = DEFAULT_MODEL_PATH) -> str:
    """Return the SHA-256 of the artifact file, raising if it does not exist."""
    path = Path(path)
    if not path.exists():
        raise PredictionError(
            f"{path} does not exist, so it has no digest; build it with "
            f"`{REBUILD_COMMAND}`"
        )
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- #
# Input handling
# --------------------------------------------------------------------------- #


def _as_frame(frame) -> pd.DataFrame:
    """Return ``frame`` as a DataFrame, accepting a dict or a list of dicts.

    A ``dict`` is one row, a list of dicts is one row per element, and a
    DataFrame is used as given (the caller's object is never mutated --
    :func:`src.data.clean_inference_frame` copies before cleaning). Anything else
    raises :class:`PredictionError` instead of being guessed at, so a wrong call
    cannot silently score a transposed or empty matrix.
    """
    if isinstance(frame, pd.DataFrame):
        table = frame
    elif isinstance(frame, dict):
        table = pd.DataFrame([frame])
    elif isinstance(frame, (list, tuple)):
        if not all(isinstance(row, dict) for row in frame):
            raise PredictionError(
                "a sequence input must be a list of dicts (one dict per customer), "
                f"got elements of type {sorted({type(row).__name__ for row in frame})}"
            )
        table = pd.DataFrame(list(frame))
    else:
        raise PredictionError(
            "predict accepts a pandas DataFrame, a dict or a list of dicts, got "
            f"{type(frame).__name__}"
        )
    if len(table) == 0:
        raise PredictionError(
            "no rows to score: the input is empty. Pass at least one customer row "
            "with the 19 model feature columns."
        )
    return table


def _clean_rows(frame) -> pd.DataFrame:
    """Clean a scoring frame with the training path's rules.

    The scoring path must use the *same* cleaning and validation as training --
    :func:`src.data.clean_inference_frame` -- otherwise a padded category, a
    text ``TotalCharges`` or an ignored ``Churn`` column could mean something
    different here than it did when the pipeline was fitted. Any cleaning failure
    (a missing feature or a value that is empty after stripping) is re-raised as
    :class:`PredictionError` with the original reason; a categorical level outside
    the known domain is rejected by the feature step's rule R6 guard, which
    :func:`predict_proba` surfaces the same way. An unknown level is therefore
    **reported**, never silently encoded as an all-zero block.
    """
    table = _as_frame(frame)
    try:
        return clean_inference_frame(table)
    except DataCleaningError as error:
        raise PredictionError(
            f"the input rows are not valid model input: {error}"
        ) from error


# --------------------------------------------------------------------------- #
# Artifact construction
# --------------------------------------------------------------------------- #


def _read_tuning_table(path: Path | str) -> pd.DataFrame:
    """Read the committed T3.5 table (evidence, never a constant)."""
    path = Path(path)
    if not path.exists():
        raise PredictionError(
            f"{path} does not exist; T3.5 owns it, so run "
            "`.venv/bin/python -m src.tuning` before building the artifact"
        )
    return pd.read_csv(path)


def build_artifact(
    train_frame: pd.DataFrame | None = None,
    validation_frame: pd.DataFrame | None = None,
    *,
    tuning_path: Path | str = DEFAULT_TUNING_PATH,
) -> dict[str, object]:
    """Fit the designated candidate once and return the serialisable artifact.

    The sequence is the one Phase 4 established, with nothing re-chosen:

    1. the hyperparameters come from the **committed** T3.5 table
       (:func:`src.tuning.selected_parameters`), never from a literal here;
    2. the **designated candidate** is recomputed from validation evidence with
       the pre-specified T4.2 rule (:func:`src.threshold.designate_candidate`
       over :func:`src.evaluation.validation_predictions`). Those three fits are
       report-only: they decide *which* configuration is serialised, and they
       are needed because the designation rule reads all three tuned pipelines'
       validation PR-AUC. No test row is loaded;
    3. the designated configuration is rebuilt from scratch and fitted **once**
       on all ``train_frame`` rows, and its fitted-parameter fingerprint is
       asserted equal to the designation fit's, so the serialised preprocessing
       is a training-only fit;
    4. the threshold is **recomputed** from that pipeline's validation
       probabilities with :func:`src.threshold.select_threshold` (F2, beta = 2),
       and the fitted parameters are asserted unchanged across the scoring call.

    ``train_frame``/``validation_frame`` default to the saved splits through the
    two train/validation-only loaders. Passing explicit frames (tests do) means
    nothing is loaded at all. Raises :class:`PredictionError` on any violation.
    """
    if train_frame is None:
        train_frame = load_clean_train_frame()
    if validation_frame is None:
        validation_frame = load_validation_frame()

    table = _read_tuning_table(tuning_path)
    try:
        selected = selected_parameters(table)
    except ValueError as error:  # src.tuning.TuningError
        raise PredictionError(
            f"{tuning_path} cannot be read as a T3.5 result: {error}"
        ) from error

    declared_rows = int(table["n_train_rows"].astype("int64").iloc[0])
    if declared_rows != int(len(train_frame)):
        raise PredictionError(
            f"the T3.5 table was computed on {declared_rows} training rows but the "
            f"training frame has {int(len(train_frame))}; the selected "
            "hyperparameters would be refitted on the wrong rows"
        )

    predictions = validation_predictions(
        train_frame, validation_frame, models=TUNED_MODELS, tuning_path=tuning_path
    )
    decision = designate_candidate(predictions, tuning_path=tuning_path)
    model = str(decision["designated_candidate"])
    if not model.startswith(TUNED_PREFIX):
        raise PredictionError(
            f"the designated candidate {model!r} is not one of the T3.5 tuned "
            f"pipelines {list(TUNED_MODELS)}"
        )
    family = model[len(TUNED_PREFIX):]
    params = dict(selected[family])

    pipeline, _, _ = fit_model_pipeline(
        train_frame, build_estimator(family, params)
    )
    fingerprint = fitted_parameters_fingerprint(pipeline)
    if fingerprint != predictions.fingerprints[model]:
        raise PredictionError(
            f"{model}: the preprocessing fitted for the artifact differs from the "
            "designation fit; the artifact would not be the model T4.2 designated"
        )

    validation_features, validation_target = training_features_and_target(
        validation_frame
    )
    before = fitted_parameters_fingerprint(pipeline)
    probabilities = np.asarray(
        pipeline.predict_proba(validation_features)[:, 1], dtype="float64"
    )
    if fitted_parameters_fingerprint(pipeline) != before:
        raise PredictionError(
            f"{model}: scoring the validation rows changed the fitted parameters; "
            "validation rows must only be transformed"
        )

    selection = select_threshold(probabilities, validation_target)
    metrics = {
        "n_eval_rows": int(selection["n_eval_rows"]),
        "prevalence": float(np.asarray(validation_target, dtype="float64").mean()),
        "threshold": float(selection["threshold"]),
        "pr_auc": float(selection["pr_auc"]),
        "roc_auc": float(selection["roc_auc"]),
        "precision": float(selection["precision"]),
        "recall": float(selection["recall"]),
        "f1": float(selection["f1"]),
        "f2": float(selection["f2"]),
        "flagged": int(selection["flagged"]),
        "flagged_share": float(selection["flagged_share"]),
    }

    return {
        "format_version": int(FORMAT_VERSION),
        "model": model,
        "family": family,
        "params": params,
        "threshold": float(selection["threshold"]),
        "objective": str(selection["objective"]),
        "objective_value": float(selection["objective_value"]),
        "beta": float(selection["beta"]),
        "trained_rows": int(len(train_frame)),
        "n_validation_rows": int(metrics["n_eval_rows"]),
        "validation_prevalence": float(metrics["prevalence"]),
        "validation_metrics": metrics,
        "fingerprint": fingerprint,
        "fingerprint_digest": _fingerprint_digest(fingerprint),
        "created_with": _versions(),
        "pipeline": pipeline,
    }


def _check_artifact(artifact) -> dict[str, object]:
    """Validate an artifact mapping and return it (raises :class:`PredictionError`)."""
    if not isinstance(artifact, dict):
        raise PredictionError(
            f"an artifact must be a dict, got {type(artifact).__name__}"
        )
    missing = [key for key in ARTIFACT_KEYS if key not in artifact]
    extra = [key for key in artifact if key not in ARTIFACT_KEYS]
    if missing or extra:
        raise PredictionError(
            f"the artifact does not match the documented schema: missing {missing}, "
            f"unexpected {extra}; rebuild it with `{REBUILD_COMMAND}`"
        )
    if int(artifact["format_version"]) != FORMAT_VERSION:
        raise PredictionError(
            f"artifact format version {artifact['format_version']} is not the "
            f"supported {FORMAT_VERSION}; rebuild it with `{REBUILD_COMMAND}`"
        )
    pipeline = artifact["pipeline"]
    if not hasattr(pipeline, "predict_proba"):
        raise PredictionError(
            "the artifact's pipeline has no predict_proba; it is not a fitted "
            f"classifier. Rebuild it with `{REBUILD_COMMAND}`"
        )
    threshold = artifact["threshold"]
    if isinstance(threshold, bool) or not isinstance(
        threshold, (int, float, np.floating, np.integer)
    ):
        raise PredictionError(f"the artifact threshold is not a number: {threshold!r}")
    if not 0.0 <= float(threshold) <= 1.0:
        raise PredictionError(
            f"the artifact threshold {float(threshold)} is outside [0, 1]"
        )
    metrics = artifact["validation_metrics"]
    if not isinstance(metrics, dict):
        raise PredictionError("the artifact's validation_metrics must be a dict")
    absent = [key for key in VALIDATION_METRIC_KEYS if key not in metrics]
    if absent:
        raise PredictionError(
            f"the artifact's validation_metrics is missing {absent}; rebuild it "
            f"with `{REBUILD_COMMAND}`"
        )
    return artifact


# --------------------------------------------------------------------------- #
# Saving and loading
# --------------------------------------------------------------------------- #


def save_artifact(
    artifact: dict[str, object],
    path: Path | str = DEFAULT_MODEL_PATH,
) -> Path:
    """Pickle ``artifact`` to ``path`` and write the sibling JSON manifest.

    The whole dict is dumped as **one** object, so loading cannot produce a
    pipeline and a threshold from two different builds. The manifest is the
    human-readable half (:data:`MANIFEST_KEYS`) and is written with sorted keys,
    a fixed indent and ``\\n`` line endings, so it is byte-identical on re-run.
    Parent directories are created. Returns the artifact path.
    """
    checked = _check_artifact(artifact)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(checked, path)

    manifest = {key: checked[key] for key in MANIFEST_KEYS}
    manifest["artifact_filename"] = path.name
    manifest_path(path).write_text(_json_text(manifest), encoding="utf-8", newline="\n")
    return path


def load_artifact(path: Path | str = DEFAULT_MODEL_PATH) -> dict[str, object]:
    """Load and validate a saved artifact.

    Raises :class:`PredictionError` -- naming the rebuild command -- when the file
    is missing or cannot be read as an artifact, so a clean clone without the
    git-ignored ``models/`` directory gets an instruction instead of a traceback.
    """
    path = Path(path)
    if not path.exists():
        raise PredictionError(
            f"{path} does not exist. The artifact is not committed (trained "
            f"binaries are regenerated, see .gitignore); rebuild it with "
            f"`{REBUILD_COMMAND}`"
        )
    try:
        artifact = joblib.load(path)
    except Exception as error:  # noqa: BLE001 - any unpickling failure is fatal here
        raise PredictionError(
            f"{path} could not be read as a joblib artifact ({error}); rebuild it "
            f"with `{REBUILD_COMMAND}`"
        ) from error
    return _check_artifact(artifact)


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def predict_proba(frame, artifact: dict[str, object] | None = None) -> np.ndarray:
    """Return the churn probability of every row in ``frame``.

    ``frame`` may be a DataFrame, a dict (one customer) or a list of dicts;
    ``customerID`` and ``Churn`` are ignored if present and the 19 feature
    columns are required. ``artifact=None`` loads the saved artifact. The
    returned array is ``float64``, one entry per input row, in input order.
    """
    resolved = load_artifact() if artifact is None else _check_artifact(artifact)
    features = _clean_rows(frame)
    try:
        probabilities = resolved["pipeline"].predict_proba(features)[:, 1]
    except DataCleaningError as error:
        # The T2.3 domain guard (rule R6) lives in the pipeline's feature step, so
        # an unseen category surfaces here rather than from clean_inference_frame.
        raise PredictionError(
            f"the input rows are not valid model input: {error}"
        ) from error
    values = np.asarray(probabilities, dtype="float64")
    if values.shape != (len(features),):
        raise PredictionError(
            f"the pipeline returned {values.shape} probabilities for "
            f"{len(features)} rows"
        )
    return values


def predict_churn(
    frame, artifact: dict[str, object] | None = None
) -> pd.DataFrame:
    """Return one row per input with the probability and the contact decision.

    Columns (:data:`PREDICTION_COLUMNS`): ``churn_probability`` (float in
    [0, 1]), ``churn_prediction`` (0/1, ``probability >= threshold``) and
    ``threshold`` (the artifact's value, repeated) so the decision can be audited
    without re-opening the artifact. Input order is preserved.
    """
    resolved = load_artifact() if artifact is None else _check_artifact(artifact)
    threshold = float(resolved["threshold"])
    probabilities = predict_proba(frame, resolved)
    return pd.DataFrame(
        {
            "churn_probability": probabilities,
            "churn_prediction": (probabilities >= threshold).astype("int64"),
            "threshold": np.full(probabilities.shape[0], threshold, dtype="float64"),
        },
        columns=list(PREDICTION_COLUMNS),
    )


# --------------------------------------------------------------------------- #
# The model card
# --------------------------------------------------------------------------- #


def availability_hypotheses() -> int:
    """Return how many T2.3 availability hypotheses the model card must disclose.

    Counted from the two committed registries in :mod:`src.features` -- the
    admitted and the rejected hypotheses -- so the card cannot quote a total the
    feature module has moved past.

    *How many of them are verified* is deliberately not returned: verification
    needs a signup, snapshot or churn date, this cross-sectional file has none,
    and ``reports/eda.md`` sections 7.2 and 9.1 record that audit. It is a
    standing property of the data, not a number this build measures, which is why
    the card labels it as such instead of claiming it was computed.
    """
    return len(ADMITTED_FEATURES) + len(REJECTED_FEATURES)

def model_card(
    artifact: dict[str, object],
    *,
    artifact_path: Path | str = DEFAULT_MODEL_PATH,
) -> str:
    """Render ``reports/model_card.md`` as a deterministic string.

    Everything except the artifact's SHA-256 comes from the artifact itself; the
    digest is read from ``artifact_path`` so the card names the exact local file
    it describes. No timestamp and no absolute path is written, so two builds in
    the same environment render the same bytes.
    """
    checked = _check_artifact(artifact)
    digest = artifact_digest(artifact_path)
    metrics = checked["validation_metrics"]
    params = checked["params"]
    fingerprint = checked["fingerprint"]
    versions = checked["created_with"]
    width = len(fingerprint["output_features"])
    threshold = float(checked["threshold"])
    hypotheses = availability_hypotheses()

    lines: list[str] = []
    add = lines.append

    add("# Model card: churn pipeline (T5.1)")
    add("")
    add(
        "Generated by `src/predict.py` from the fitted artifact. Every "
        "artifact-derived number below is computed on each build -- nothing "
        "measured is typed in -- so this file is regenerated by the rebuild "
        "command in section 6, never edited by hand. The one claim quoted from "
        "the data audit is labelled where it appears."
    )
    add("")
    add(
        "> **Scope.** Retrospective classification on a cross-sectional snapshot "
        f"({int(checked['trained_rows']):,} training rows and "
        f"{int(checked['n_validation_rows']):,} validation rows; the test split is "
        "not read by this module). The dataset has no signup, snapshot or churn "
        "date, so **none of the "
        f"{hypotheses} availability hypotheses registered in `src/features.py` can "
        "be verified** (`reports/eda.md` sections 7.2 and 9.1 record 0 of "
        f"{hypotheses}; the total is counted from those registries, while the "
        "audit verdict itself is a standing property of the data, not a "
        "measurement this build makes). **Nothing here is a forecast of future "
        "churn**, and a serialised model is a reproducible artifact, not a "
        "deployment claim."
    )
    add("")

    add("## 1. What the model is")
    add("")
    add(
        f"The **`{checked['model']}`** pipeline: the candidate T4.2 designated "
        "(by a pre-specified validation rule, not by a test-set number) and T4.4 "
        "evaluated once on the test split. It is one `Pipeline` of four steps, "
        "fitted end to end:"
    )
    add("")
    add("```")
    add("clean -> features -> preprocessor -> model")
    add("```")
    add("")
    add(
        "- `clean` -- the documented cleaning rules (R1-R8): `customerID` and "
        "`Churn` dropped if present, `TotalCharges` text parsed, the blank "
        "`TotalCharges` of a `tenure == 0` customer repaired to 0.0, categories "
        "stripped. Stateless, so it cannot carry information between rows."
    )
    add(
        "- `features` -- the engineered flags of T2.4 (`new_customer_flag`, "
        "`autopay_flag`, `addon_count`); stateless."
    )
    add(
        f"- `preprocessor` -- `StandardScaler` on the selected billing block, "
        f"unscaled passthrough for the integer indicators and one-hot encoding "
        f"(`handle_unknown=\"ignore\"`) for the 15 nominal columns: "
        f"**{width} model columns** in total (the width of the matrix the "
        f"estimator receives)."
    )
    add(
        f"- `model` -- **{checked['family']}**, the T3.5 tuned configuration, "
        "with `random_state=42` fixed wherever the estimator accepts it."
    )
    add("")
    add(
        f"Hyperparameters (read from the committed `reports/tuning_results.csv`, "
        f"never from a literal in `src/`): **`{_params_text(params)}`**."
    )
    add("")
    add(
        "Target: `Churn`, encoded `No -> 0`, `Yes -> 1`; the positive class is "
        "the customer who churns. `customerID` is never a feature."
    )
    add("")

    add("## 2. The decision threshold and its provenance")
    add("")
    add(_md_table(
        ["item", "value"],
        [
            ["threshold", _fixed(threshold)],
            ["decision rule", "contact when `churn_probability >= threshold`"],
            ["objective", f"`{checked['objective']}` (F-beta) with beta = {_fixed(checked['beta'], 1)}"],
            ["objective value on validation", _fixed(checked["objective_value"])],
            ["selected on", f"{int(checked['n_validation_rows']):,} validation rows"],
            ["provenance", "validation split only; recomputed on every build, never hardcoded"],
        ],
    ))
    add("")
    add(
        "The threshold is the candidate that maximises **F-beta with beta = 2** "
        "(recall weighted twice as heavily as precision, because a missed churner "
        "costs a lost customer while a wasted contact costs one campaign touch) "
        "over an exhaustive candidate set -- every observed validation probability "
        "union a 0.001 lattice on [0, 1] -- with the larger threshold winning an "
        "exact tie. `beta` is a documented campaign rule parameter, not a measured "
        "value. The selection runs on the validation probabilities on every build "
        "(`src.threshold.select_threshold`); the number above is therefore an "
        "output of this build, not a constant shipped in the code. It was fixed on "
        "validation **before** the single test read of T4.4 and was not revisited."
    )
    add("")

    add("## 3. Training data and preprocessing")
    add("")
    add(_md_table(
        ["item", "value"],
        [
            ["training rows", f"{int(checked['trained_rows']):,}"],
            ["validation rows scored", f"{int(metrics['n_eval_rows']):,}"],
            ["validation churn prevalence", _fixed(metrics["prevalence"])],
            ["test rows used by this module", "0"],
            ["preprocessing fingerprint (SHA-256)", f"`{checked['fingerprint_digest']}`"],
        ],
    ))
    add("")
    add(
        f"The pipeline is fitted **once** on the "
        f"{int(checked['trained_rows']):,} training rows, so the "
        "scaler means/scales and the one-hot vocabulary are training-only. The "
        "validation rows are only transformed, and their fitted-parameter "
        "fingerprint is asserted unchanged across the scoring call. The fingerprint "
        "digest above is the SHA-256 of the fitted state (categories, means, scales "
        "and output column names), so a silently different preprocessing changes "
        "it."
    )
    add("")

    add("## 4. Validation metrics at the chosen threshold")
    add("")
    add(_md_table(
        ["metric", "value"],
        [
            ["PR-AUC", _fixed(metrics["pr_auc"])],
            ["ROC-AUC", _fixed(metrics["roc_auc"])],
            ["precision", _fixed(metrics["precision"])],
            ["recall", _fixed(metrics["recall"])],
            ["F1", _fixed(metrics["f1"])],
            ["F2", _fixed(metrics["f2"])],
            ["flagged", f"{int(metrics['flagged']):,}"],
            ["flagged share", _fixed(metrics["flagged_share"])],
        ],
    ))
    add("")
    add(
        "PR-AUC and ROC-AUC are threshold-free; precision, recall, F1, F2 and the "
        "flagged counts describe the operating point the threshold selects. These "
        "are the rows the threshold was chosen on, so they carry that selection "
        "optimism. They are recorded here as provenance for the artifact, not as a "
        "generalisation estimate; the project's one held-out estimate is the "
        "single test read in `reports/final_evaluation.md`."
    )
    add("")

    add("## 5. The artifact")
    add("")
    add(_md_table(
        ["item", "value"],
        [
            ["artifact", f"`models/{Path(artifact_path).name}` (git-ignored)"],
            ["manifest", f"`models/{DEFAULT_MANIFEST_NAME}` (git-ignored)"],
            ["artifact SHA-256", f"`{digest}`"],
            ["artifact format version", str(int(checked["format_version"]))],
            ["built with", ", ".join(f"{key} {value}" for key, value in versions.items())],
        ],
    ))
    add("")
    add(
        "**The artifact is not committed.** `.gitignore` ignores `models/*` as a "
        "pre-existing convention -- trained binaries are regenerated, never "
        "versioned -- so the versioned evidence is this card plus `src/predict.py` "
        "and the one command below. The SHA-256 identifies *this* local file: "
        "`joblib` bytes are not claimed byte-identical across environments or "
        "library versions, while the **predictions** are required to be identical "
        "across rebuilds (`tests/test_predict.py` asserts it)."
    )
    add("")

    add("## 6. Rebuild and usage")
    add("")
    add("```bash")
    add(REBUILD_COMMAND)
    add("```")
    add("")
    add(
        "That command fits the designated pipeline, writes "
        f"`models/{Path(artifact_path).name}`, its manifest and this card, and "
        "prints the summary. Scoring a customer row:"
    )
    add("")
    add("```python")
    add("from src.predict import predict_churn, SAMPLE_ROW")
    add("")
    add("result = predict_churn(SAMPLE_ROW)   # dict, list of dicts or DataFrame")
    add("#   churn_probability  churn_prediction  threshold")
    add("```")
    add("")
    add(
        "`predict_churn` returns one row per input with `churn_probability` "
        "(float), `churn_prediction` (0/1, `probability >= threshold`) and the "
        "`threshold` used, so the decision is auditable. `customerID` and `Churn` "
        "are ignored if present; the 19 feature columns are required. An unknown "
        "categorical level or a missing feature is **reported** as a "
        "`PredictionError` rather than silently encoded, because the T2.3 domain "
        "guard runs before the encoder."
    )
    add("")

    add("## 7. Limitations")
    add("")
    add(
        "- **Retrospective, not prospective.** Cross-sectional snapshot with no "
        f"signup, snapshot or churn date; none of the {hypotheses} availability "
        "hypotheses registered in `src/features.py` can be verified. The output "
        "is a within-sample risk score, **not a forecast** of future churn."
    )
    add(
        "- **The threshold is an operating point, not a property of the model.** "
        "F2 encodes an assumed cost ratio between a missed churner and a wasted "
        "touch; a different campaign budget implies a different threshold."
    )
    add(
        "- **Selection optimism is carried, not removed.** Hyperparameters were "
        "chosen on training CV (T3.5) and the model and threshold on validation "
        "(T4.2); nested CV was not run. The validation metrics above are the rows "
        "the choice was made on."
    )
    add(
        "- **No calibration guarantee.** The probabilities are used as a ranking "
        "and as a fixed cut; whether they are calibrated for a budget is "
        "unverified."
    )
    add(
        "- **The test split is not touched by this module.** No test row is "
        "loaded, scored or referenced: `build_artifact` reads training and "
        "validation rows only, and the scoring path reads only the caller's rows. "
        "The single test evaluation remains the one in "
        "`reports/final_evaluation.md`."
    )
    add(
        "- **The artifact is not committed and must be rebuilt.** A clone without "
        "`models/` needs one command; a stale artifact can only be detected by "
        "rebuilding it and comparing the fingerprint digest above."
    )
    add(
        "- **Not a deployment claim.** No monitoring, drift detection, retraining "
        "schedule, latency budget or serving path exists; this is a portfolio "
        "artifact for a retrospective analysis."
    )
    add("")

    return "\n".join(lines) + "\n"


def write_model_card(
    artifact: dict[str, object],
    *,
    path: Path | str = DEFAULT_MODEL_CARD_PATH,
    artifact_path: Path | str = DEFAULT_MODEL_PATH,
) -> Path:
    """Write :func:`model_card` to ``path`` (UTF-8, ``\\n`` endings); return it."""
    path = Path(path)
    if path.suffix != ".md":
        raise PredictionError(f"the model card is markdown, got {path.suffix!r}")
    text = model_card(artifact, artifact_path=artifact_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #


def _display(path: Path) -> str:
    """Render a path relative to the project root when possible."""
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _build_command() -> int:
    """Build, save, write the card and print a summary."""
    artifact = build_artifact()
    path = save_artifact(artifact)
    card = write_model_card(artifact, artifact_path=path)
    manifest = manifest_path(path)
    metrics = artifact["validation_metrics"]

    print(
        "fitted the designated T3.5 candidate once on the training rows; the test "
        "split is not loaded, selected or scored"
    )
    print(f"model:      {artifact['model']}")
    print(f"params:     {_params_text(artifact['params'])}")
    print(f"rows:       {int(artifact['trained_rows']):,} training, "
          f"{int(artifact['n_validation_rows']):,} validation")
    print(
        f"threshold:  {_fixed(artifact['threshold'])} "
        f"({artifact['objective']}, beta = {_fixed(artifact['beta'], 1)}; "
        "recomputed on validation, not hardcoded)"
    )
    print(
        f"validation: PR-AUC {_fixed(metrics['pr_auc'])}, "
        f"ROC-AUC {_fixed(metrics['roc_auc'])}, "
        f"precision {_fixed(metrics['precision'])}, recall {_fixed(metrics['recall'])}"
    )
    print(f"fingerprint: {artifact['fingerprint_digest']}")
    print()
    for label, written in (("artifact", path), ("manifest", manifest), ("card", card)):
        digest = hashlib.sha256(written.read_bytes()).hexdigest()
        size = f"{written.stat().st_size:,} bytes, " if label == "artifact" else ""
        print(f"{label:9s} {_display(written)} ({size}sha256 {digest})")
    return 0


def _sample_command() -> int:
    """Score the documented illustrative row and print probability and class."""
    artifact = load_artifact()
    result = predict_churn(SAMPLE_ROW, artifact)
    row = result.iloc[0]
    threshold = float(artifact["threshold"])
    probability = float(row["churn_probability"])
    predicted = int(row["churn_prediction"])
    print("sample input: the documented illustrative row in src/predict.py "
          "(synthetic, not a real customer)")
    print(f"model:            {artifact['model']}")
    print(f"threshold:        {_fixed(threshold)}")
    print(f"churn_probability: {_fixed(probability)}")
    print(
        f"churn_prediction:  {predicted} "
        f"({'contact' if predicted == 1 else 'do not contact'} at "
        f"{'probability >= threshold' if predicted == 1 else 'probability < threshold'})"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run ``build`` or ``--sample``; return the process exit code."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments:
        print(USAGE, end="")
        return 2
    command = arguments[0]
    if command == "build":
        return _build_command()
    if command == "--sample":
        return _sample_command()
    print(f"unknown command {command!r}\n", file=sys.stderr)
    print(USAGE, end="", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
