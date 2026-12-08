"""Tests for T5.1: the serialised churn pipeline and ``src/predict.py``.

What is checked
---------------
1. **The artifact records the committed decision.** The designated candidate,
   its hyperparameters, the training/validation row counts and the validation
   metrics equal the committed T3.5/T4.4 evidence; nothing is re-chosen here.
2. **Threshold provenance.** The stored threshold is *recomputed* from the
   validation probabilities with :func:`src.threshold.select_threshold` and
   equals the value the committed ``reports/threshold_analysis.md`` records for
   the designated candidate. The number is pinned **here** (never in ``src/``).
3. **The prediction contract.** One row per input, probability in [0, 1],
   ``churn_prediction == (probability >= threshold)``, dict/list/DataFrame all
   accepted, ``customerID``/``Churn`` ignored, input order preserved.
4. **Input validation.** A missing feature column raises; an unknown categorical
   level is *reported* (the T2.3 domain guard runs before the encoder's
   ``handle_unknown="ignore"``), never silently encoded; an empty or wrongly
   typed input raises the same way.
5. **Determinism.** Building twice gives identical predictions, a byte-identical
   manifest and a byte-identical model card, and the serialised preprocessing
   equals a training-only reference fit. The artifact file itself is built into
   ``tmp_path`` so no test depends on the git-ignored ``models/`` directory
   existing in the working tree.
6. **No test-set use.** An AST guard shows the module calls no split loader and
   that the two frame loaders are reachable only from the build path.
7. **No frozen statistics.** No uppercase float constant, no pinned score in the
   source, and ``python -O -c "import src.predict"`` succeeds.

Runtime
-------
One build costs about 5 s (the designation rule needs the three T3.5 fits, then
the artifact pipeline is fitted once), so the build is a module-scoped fixture.
"""

from __future__ import annotations

import ast
import hashlib
import json
import pathlib
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import src.predict as predict_module
from src.data import FEATURE_COLUMNS, fitted_parameters_fingerprint
from src.modeling import load_validation_frame
from src.preprocessing import (
    build_model_pipeline,
    load_clean_train_frame,
    training_features_and_target,
)
from src.predict import (
    ARTIFACT_KEYS,
    DEFAULT_MODEL_CARD_PATH,
    MANIFEST_KEYS,
    PREDICTION_COLUMNS,
    REBUILD_COMMAND,
    SAMPLE_ROW,
    PredictionError,
    artifact_digest,
    build_artifact,
    load_artifact,
    main,
    manifest_path,
    model_card,
    predict_churn,
    predict_proba,
    save_artifact,
    write_model_card,
)
from src.threshold import DEFAULT_TUNING_PATH, select_threshold
from src.tuning import selected_parameters

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
THRESHOLD_REPORT = PROJECT_ROOT / "reports" / "threshold_analysis.md"

#: The committed T4.2/T4.4 decision and evidence, copied from the reports as
#: evidence. It lives in the test suite (never in ``src``) so a silent change to
#: the designated model, the threshold or a validation metric fails loudly.
PINNED_MODEL = "tuned_logistic_regression"
PINNED_FAMILY = "logistic_regression"
PINNED_PARAMS = {"C": 0.01, "class_weight": "balanced"}
PINNED_THRESHOLD = 0.368587
PINNED_TRAIN_ROWS = 4507
PINNED_VALIDATION_ROWS = 1127
PINNED_PR_AUC = 0.674360
PINNED_ROC_AUC = 0.852023
PINNED_PRECISION = 0.450085
PINNED_RECALL = 0.889632
PINNED_FLAGGED = 591

#: Loaders that would let the module reach validation/test rows by name.
FORBIDDEN_SPLIT_LOADERS = {
    "get_splits",
    "load_or_create_split_indices",
    "split_frames_for_verification",
    "clean_splits",
    "describe_splits",
    "load_raw",
}

#: The only functions allowed to call a frame loader: the build path.
FRAME_LOADERS = {"load_clean_train_frame", "load_validation_frame"}

#: Three documented, synthetic rows covering different segments. They are inputs,
#: not measurements: no row is taken from any split.
OTHER_ROWS = [
    {
        **SAMPLE_ROW,
        "tenure": 60,
        "Contract": "Two year",
        "MonthlyCharges": 45.0,
        "TotalCharges": 2700.0,
        "PaymentMethod": "Credit card (automatic)",
        "PaperlessBilling": "No",
    },
    {
        **SAMPLE_ROW,
        "tenure": 30,
        "Contract": "One year",
        "InternetService": "DSL",
        "MultipleLines": "No",
        "MonthlyCharges": 55.0,
        "TotalCharges": 1650.0,
    },
]
TEST_ROWS = [SAMPLE_ROW, *OTHER_ROWS]


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def train_frame() -> pd.DataFrame:
    """Cleaned training rows only."""
    return load_clean_train_frame()


@pytest.fixture(scope="module")
def validation_frame() -> pd.DataFrame:
    """Cleaned validation rows only (scored, never fitted)."""
    return load_validation_frame()


@pytest.fixture(scope="module")
def artifact_dir(tmp_path_factory) -> pathlib.Path:
    """A throw-away directory outside the repository's git-ignored ``models/``."""
    return tmp_path_factory.mktemp("churn_artifact")


@pytest.fixture(scope="module")
def saved(artifact_dir):
    """Build the artifact once and save it into the temporary directory."""
    artifact = build_artifact()
    path = save_artifact(artifact, artifact_dir / "churn_pipeline.joblib")
    return artifact, path


@pytest.fixture(scope="module")
def artifact(saved) -> dict[str, object]:
    """The in-memory artifact."""
    return saved[0]


@pytest.fixture(scope="module")
def artifact_path(saved) -> pathlib.Path:
    """The saved artifact path (its manifest is a sibling)."""
    return saved[1]


def _module_tree() -> ast.Module:
    source = (PROJECT_ROOT / "src" / "predict.py").read_text(encoding="utf-8")
    return ast.parse(source)


def _called_function_names(node) -> set[str]:
    """Names of every function/method call inside an AST node (not raw text)."""
    names: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            target = child.func
            if isinstance(target, ast.Name):
                names.add(target.id)
            elif isinstance(target, ast.Attribute):
                names.add(target.attr)
    return names


# --------------------------------------------------------------------------- #
# 1. The artifact records the committed decision
# --------------------------------------------------------------------------- #


def test_artifact_matches_the_committed_t3_5_selection(artifact):
    assert artifact["model"] == PINNED_MODEL
    assert artifact["family"] == PINNED_FAMILY
    assert artifact["params"] == PINNED_PARAMS
    assert artifact["trained_rows"] == PINNED_TRAIN_ROWS
    assert artifact["n_validation_rows"] == PINNED_VALIDATION_ROWS

    # The hyperparameters are read from the committed table, not typed in src/.
    table = pd.read_csv(DEFAULT_TUNING_PATH)
    assert artifact["params"] == selected_parameters(table)[PINNED_FAMILY]


def test_artifact_has_the_documented_schema(artifact):
    assert set(artifact) == set(ARTIFACT_KEYS)
    assert artifact["format_version"] == predict_module.FORMAT_VERSION
    assert hasattr(artifact["pipeline"], "predict_proba")
    assert set(artifact["created_with"]) >= {"python", "scikit-learn", "pandas"}
    assert set(artifact["validation_metrics"]) == set(
        predict_module.VALIDATION_METRIC_KEYS
    )
    digest = artifact["fingerprint_digest"]
    assert re.fullmatch(r"[0-9a-f]{64}", digest), digest
    assert digest == hashlib.sha256(
        json.dumps(artifact["fingerprint"], sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def test_validation_metrics_match_the_committed_report(artifact):
    metrics = artifact["validation_metrics"]
    assert metrics["pr_auc"] == pytest.approx(PINNED_PR_AUC, abs=5e-7)
    assert metrics["roc_auc"] == pytest.approx(PINNED_ROC_AUC, abs=5e-7)
    assert metrics["precision"] == pytest.approx(PINNED_PRECISION, abs=5e-7)
    assert metrics["recall"] == pytest.approx(PINNED_RECALL, abs=5e-7)
    assert metrics["flagged"] == PINNED_FLAGGED
    assert metrics["n_eval_rows"] == PINNED_VALIDATION_ROWS


# --------------------------------------------------------------------------- #
# 2. Threshold provenance: recomputed on validation, never hardcoded
# --------------------------------------------------------------------------- #


def test_threshold_is_recomputed_from_the_validation_probabilities(
    artifact, validation_frame
):
    probabilities = predict_proba(validation_frame, artifact)
    recomputed = select_threshold(probabilities, validation_frame["Churn"])

    assert artifact["threshold"] == recomputed["threshold"]
    assert artifact["threshold"] == artifact["validation_metrics"]["threshold"]
    assert artifact["threshold"] == pytest.approx(PINNED_THRESHOLD, abs=5e-7)
    assert artifact["beta"] == recomputed["beta"] == 2.0
    assert artifact["objective"] == recomputed["objective"] == "fbeta"
    assert artifact["objective_value"] == pytest.approx(
        recomputed["objective_value"], abs=1e-12
    )


def test_threshold_equals_the_value_in_the_committed_report(artifact):
    text = THRESHOLD_REPORT.read_text(encoding="utf-8")
    match = re.search(r"the selected threshold is \*\*([0-9.]+)\*\*", text)
    assert match, "reports/threshold_analysis.md must record the chosen threshold"
    recorded = float(match.group(1))

    assert recorded == pytest.approx(PINNED_THRESHOLD, abs=5e-7)
    assert artifact["threshold"] == pytest.approx(recorded, abs=5e-7)
    assert PINNED_MODEL in text


# --------------------------------------------------------------------------- #
# 3. Round trip and the prediction contract
# --------------------------------------------------------------------------- #


def test_round_trip_predictions_are_identical(
    artifact, artifact_path, validation_frame
):
    loaded = load_artifact(artifact_path)
    assert loaded["threshold"] == artifact["threshold"]
    assert loaded["fingerprint_digest"] == artifact["fingerprint_digest"]

    in_memory = predict_proba(validation_frame, artifact)
    from_disk = predict_proba(validation_frame, loaded)
    np.testing.assert_allclose(from_disk, in_memory, rtol=0.0, atol=1e-12)

    pd.testing.assert_frame_equal(
        predict_churn(validation_frame, loaded),
        predict_churn(validation_frame, artifact),
    )


def test_prediction_contract_for_dict_list_and_frame(artifact):
    threshold = float(artifact["threshold"])
    from_dict = predict_churn(SAMPLE_ROW, artifact)
    from_list = predict_churn(TEST_ROWS, artifact)
    from_frame = predict_churn(pd.DataFrame(TEST_ROWS), artifact)

    assert tuple(from_dict.columns) == PREDICTION_COLUMNS
    assert len(from_dict) == 1
    assert len(from_list) == len(TEST_ROWS)
    pd.testing.assert_frame_equal(from_list, from_frame)
    np.testing.assert_allclose(
        from_list["churn_probability"].to_numpy(),
        np.concatenate([np.asarray([from_dict["churn_probability"].iloc[0]]),
                        from_list["churn_probability"].to_numpy()[1:]]),
        rtol=0.0,
        atol=0.0,
    )

    probabilities = from_list["churn_probability"].to_numpy()
    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0.0).all() and (probabilities <= 1.0).all()
    np.testing.assert_array_equal(
        from_list["churn_prediction"].to_numpy(),
        (probabilities >= threshold).astype("int64"),
    )
    np.testing.assert_allclose(
        from_list["threshold"].to_numpy(),
        np.full(len(TEST_ROWS), threshold),
        rtol=0.0,
        atol=0.0,
    )
    # The documented sample is a short-tenure, month-to-month customer, so the
    # decision at the F2 cut is "contact"; asserted as a sanity check on the
    # sample, not as a model metric.
    assert int(from_dict["churn_prediction"].iloc[0]) == 1


def test_prediction_preserves_input_order(artifact):
    together = predict_proba(TEST_ROWS, artifact)
    individually = np.asarray(
        [predict_proba(row, artifact)[0] for row in TEST_ROWS], dtype="float64"
    )
    np.testing.assert_allclose(together, individually, rtol=0.0, atol=1e-12)

    reversed_rows = predict_proba(list(reversed(TEST_ROWS)), artifact)
    np.testing.assert_allclose(reversed_rows, together[::-1], rtol=0.0, atol=1e-12)


def test_prediction_ignores_a_supplied_target_and_identifier(artifact):
    row = {**SAMPLE_ROW, "customerID": "0000-TEST-ID", "Churn": "Yes"}
    plain = predict_proba(SAMPLE_ROW, artifact)
    with_extras = predict_proba(row, artifact)
    np.testing.assert_allclose(with_extras, plain, rtol=0.0, atol=0.0)

    frame = pd.DataFrame([row, row])
    assert len(predict_churn(frame, artifact)) == 2


# --------------------------------------------------------------------------- #
# 4. Input validation
# --------------------------------------------------------------------------- #


def test_missing_feature_column_raises(artifact):
    incomplete = {key: value for key, value in SAMPLE_ROW.items() if key != "tenure"}
    with pytest.raises(PredictionError) as excinfo:
        predict_churn(incomplete, artifact)
    assert "tenure" in str(excinfo.value)


def test_unknown_categorical_level_is_reported_not_silently_encoded(artifact):
    """``handle_unknown="ignore"`` never sees it: the domain guard raises first."""
    unknown = {**SAMPLE_ROW, "Contract": "Weekly"}
    with pytest.raises(PredictionError) as excinfo:
        predict_churn(unknown, artifact)
    message = str(excinfo.value)
    assert "Contract" in message and "unknown categories" in message
    # An all-zero one-hot block would be a silently plausible score; the guard
    # makes the failure explicit instead.
    assert "Weekly" in message


def test_empty_and_unsupported_inputs_raise(artifact):
    for empty in ([], pd.DataFrame()):
        with pytest.raises(PredictionError):
            predict_churn(empty, artifact)
    for wrong in ("7590-XYZ", 42, [1, 2, 3]):
        with pytest.raises(PredictionError):
            predict_churn(wrong, artifact)


# --------------------------------------------------------------------------- #
# 5. Saving, loading and determinism
# --------------------------------------------------------------------------- #


def test_saved_manifest_is_the_human_readable_half(artifact, artifact_path):
    path = manifest_path(artifact_path)
    assert path.exists()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert set(manifest) == set(MANIFEST_KEYS) | {"artifact_filename"}
    assert "pipeline" not in manifest and "fingerprint" not in manifest
    assert manifest["artifact_filename"] == artifact_path.name
    assert manifest["model"] == PINNED_MODEL
    assert manifest["threshold"] == artifact["threshold"]
    assert manifest["fingerprint_digest"] == artifact["fingerprint_digest"]


def test_load_artifact_on_a_missing_path_names_the_rebuild_command(tmp_path):
    with pytest.raises(PredictionError) as excinfo:
        load_artifact(tmp_path / "churn_pipeline.joblib")
    message = str(excinfo.value)
    assert REBUILD_COMMAND in message
    assert "does not exist" in message


def test_rebuild_is_deterministic(artifact, artifact_path, artifact_dir, validation_frame):
    second = build_artifact()
    second_path = save_artifact(second, artifact_dir / "second" / "churn_pipeline.joblib")

    assert second["fingerprint_digest"] == artifact["fingerprint_digest"]
    assert second["threshold"] == artifact["threshold"]
    np.testing.assert_allclose(
        predict_proba(validation_frame, second),
        predict_proba(validation_frame, artifact),
        rtol=0.0,
        atol=1e-12,
    )

    # The versioned evidence is byte-stable: the manifest and the model card.
    assert (
        manifest_path(second_path).read_bytes() == manifest_path(artifact_path).read_bytes()
    )
    assert model_card(second, artifact_path=second_path) == model_card(
        artifact, artifact_path=artifact_path
    )


def test_model_card_records_the_required_facts(artifact, artifact_path):
    text = model_card(artifact, artifact_path=artifact_path)
    digest = artifact_digest(artifact_path)

    assert f"{PINNED_THRESHOLD:.6f}" in text
    assert "beta = 2.0" in text
    assert f"{PINNED_TRAIN_ROWS:,}" in text
    assert artifact["fingerprint_digest"] in text
    assert digest in text
    assert REBUILD_COMMAND in text
    assert PINNED_MODEL in text
    assert predict_module._params_text(PINNED_PARAMS) in text
    # Provenance, honesty and scope statements required by the brief.
    for phrase in (
        "recomputed on every build",
        "validation split only",
        "not a forecast",
        "test split",
        "not a deployment claim",
        "not committed",
        "predictions",
    ):
        assert phrase in text, phrase


def test_model_card_counts_the_availability_hypotheses_from_the_registries(
    artifact, artifact_path
):
    """The card's disclosure count must come from code, not from prose.

    ``src/features.py`` owns the T2.3 registries, so the number of hypotheses the
    card discloses is derived from them. Pinning the two registry sizes here as
    well means a change to either registry fails loudly rather than silently
    leaving the card quoting a stale total.
    """
    from src.features import ADMITTED_FEATURES, REJECTED_FEATURES

    expected = len(ADMITTED_FEATURES) + len(REJECTED_FEATURES)
    assert expected == 8
    assert predict_module.availability_hypotheses() == expected

    text = model_card(artifact, artifact_path=artifact_path)
    assert f"none of the {expected} availability hypotheses" in text
    # Both places the count appears are derived, so neither can drift.
    assert text.count(f"{expected} availability hypotheses") == 2
    source = (PROJECT_ROOT / "src" / "predict.py").read_text(encoding="utf-8")
    assert "0 of 8" not in source

def test_readme_figures_all_appear_verbatim_in_a_committed_report():
    """The README promises every figure is quoted, not computed. Check the whole page.

    An earlier version of this test checked only the headline, while the README
    claimed the *page* re-rounded nothing -- and a rounded flagged share sat
    further down. The guard is therefore a whole-file scan: every decimal figure
    of three or more places must appear verbatim in a committed report.

    The one documented exception is the sample-row output in *Usage*, which is the
    printed output of the command shown beside it (``0.900473``) rather than a
    reported measurement. The allowlist is exact, so a new exception has to be
    argued for in a diff instead of slipping in.
    """
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    reports = PROJECT_ROOT / "reports"
    corpus = "\n".join(
        path.read_text(encoding="utf-8")
        for pattern in ("*.md", "*.csv")
        for path in sorted(reports.glob(pattern))
    )
    figures = set(re.findall(r"\d+\.\d{2,}", readme))
    assert len(figures) > 20, "the scan found too few figures to be meaningful"
    exceptions = {"0.900473"}  # printed sample-row output, reproduced by the command
    unbacked = sorted(figures - exceptions)
    unbacked = [figure for figure in unbacked if figure not in corpus]
    assert not unbacked, (
        "README figures that appear in no committed report (quoted or re-rounded?): "
        f"{unbacked}"
    )

def test_readme_headline_quotes_the_report_values_without_rerounding():
    """The README promises it re-rounds nothing; this holds it to that.

    ``reports/final_evaluation.md`` is the source of the test metrics, and the
    README states them at the same six decimals. A three-decimal restatement
    would read more smoothly and would also be a second, silently different
    rendering of the same measurement.
    """
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    headline = readme.split("## Objective")[0]
    for exact in (
        "0.646417",
        "0.599562–0.693685",
        "0.843460",
        "0.821216–0.864531",
        "0.265436",
    ):
        assert exact in headline, exact
    assert "PR-AUC 0.646 " not in headline
    assert "ROC-AUC 0.843 " not in headline

def test_write_model_card_is_byte_stable_and_rejects_a_wrong_suffix(
    artifact, artifact_path, tmp_path
):
    first = write_model_card(
        artifact, path=tmp_path / "model_card.md", artifact_path=artifact_path
    )
    expected = model_card(artifact, artifact_path=artifact_path)
    assert first.read_text(encoding="utf-8") == expected
    second = write_model_card(
        artifact, path=tmp_path / "model_card.md", artifact_path=artifact_path
    )
    assert second.read_bytes() == first.read_bytes()
    assert b"\r\n" not in first.read_bytes()

    with pytest.raises(PredictionError):
        write_model_card(artifact, path=tmp_path / "model_card.txt", artifact_path=artifact_path)


def test_fingerprint_equals_a_training_only_reference_fit(artifact, train_frame):
    features, _ = training_features_and_target(train_frame)
    reference = build_model_pipeline().fit(features)
    assert artifact["fingerprint"] == fitted_parameters_fingerprint(reference)


# --------------------------------------------------------------------------- #
# 6. No test-set use
# --------------------------------------------------------------------------- #


def test_module_never_calls_a_split_loader():
    called = _called_function_names(_module_tree())
    assert not called & FORBIDDEN_SPLIT_LOADERS, (
        "src/predict.py must never load a split, "
        f"calls {sorted(called & FORBIDDEN_SPLIT_LOADERS)}"
    )
    assert "load_clean_train_frame" in called
    assert "load_validation_frame" in called


def test_frame_loaders_are_reachable_only_from_the_build_path():
    """The scoring path must score the caller's rows and load nothing."""
    functions: dict[str, set[str]] = {}
    for node in ast.walk(_module_tree()):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions[node.name] = _called_function_names(node)
    callers = {
        name for name, called in functions.items() if called & FRAME_LOADERS
    }
    assert callers == {"build_artifact"}, (
        f"only build_artifact may load a split, got {sorted(callers)}"
    )
    for scoring in ("predict_churn", "predict_proba", "load_artifact", "save_artifact"):
        assert not functions[scoring] & FRAME_LOADERS, scoring


# --------------------------------------------------------------------------- #
# 7. No frozen statistics and the sample command
# --------------------------------------------------------------------------- #


def test_module_holds_no_uppercase_float_constants():
    floats = {
        name: value
        for name, value in vars(predict_module).items()
        if name.isupper() and isinstance(value, float)
    }
    assert floats == {}, f"measured floats must not be frozen in src: {floats}"

    source = (PROJECT_ROOT / "src" / "predict.py").read_text(encoding="utf-8")
    for measured in (
        "0.368587",
        "0.744264",
        "0.674360",
        "0.852023",
        "4,507",
        "1,127",
        "1,409",
    ):
        assert measured not in source, f"{measured} is a measurement, not a constant"


def test_module_import_time_assertions_are_structural_only():
    module_asserts = [node for node in _module_tree().body if isinstance(node, ast.Assert)]
    assert module_asserts, "expected the structural import-time assertions"
    for node in module_asserts:
        assert not any(
            isinstance(child, ast.Constant) and isinstance(child.value, float)
            for child in ast.walk(node.test)
        ), "an import-time assertion compares against a float literal"


def test_module_imports_under_python_optimised_mode():
    result = subprocess.run(
        [sys.executable, "-O", "-c", "import src.predict"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


def test_sample_command_prints_the_probability_and_class(artifact, monkeypatch, capsys):
    # ``main(["--sample"])`` loads the default artifact path; the fixture artifact
    # is injected so the test never depends on the git-ignored models/ directory.
    monkeypatch.setattr(predict_module, "load_artifact", lambda *args, **kwargs: artifact)
    assert main(["--sample"]) == 0
    output = capsys.readouterr().out
    assert "churn_probability:" in output
    assert "churn_prediction:" in output
    assert f"{float(artifact['threshold']):.6f}" in output


def test_main_rejects_a_missing_or_unknown_command(capsys):
    assert main([]) == 2
    assert "usage:" in capsys.readouterr().out
    assert main(["frobnicate"]) == 2
    assert "usage:" in capsys.readouterr().err


def test_sample_row_covers_exactly_the_model_features():
    assert set(SAMPLE_ROW) == set(FEATURE_COLUMNS)
    assert DEFAULT_MODEL_CARD_PATH.suffix == ".md"
