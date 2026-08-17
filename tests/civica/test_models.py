"""Model contracts that are not about distributions.

Chiefly: a fitted model must survive being written to disk and read back.
The production model -- the one whose numbers get published for the Odense
wells -- is fitted on a training set that matches no cross-validation fold, so
it exists only once and has to be persisted rather than refitted on every
report. If the round-trip is lossy, the published numbers drift from the ones
that were checked.

These skip when the prepared artefacts are absent, so a fresh checkout still
runs the suite.
"""

from __future__ import annotations

import numpy as np
import pytest

from civica import batching, config, paths

pytestmark = pytest.mark.skipif(
    not paths.cases("dk_weekly__matched").exists(),
    reason="needs `python -m civica cases --variant dk_weekly --mode matched`")

CFG = config.load(**{"model.optim.max_epochs": 2, "model.optim.patience": 99})
Q = np.array([0.05, 0.25, 0.5, 0.75, 0.95])


@pytest.fixture(scope="module")
def batch():
    from civica import cases as cases_mod

    cases, _, _ = cases_mod.load("dk_weekly__matched")
    return batching.build_batch(cases.head(150), CFG, "dk_weekly__matched")


@pytest.mark.parametrize("name,tol", [
    ("pooled_shape", 0.0),
    ("moments_inflated", 0.0),
    ("sk:hgb", 0.0),
    # float32 state dict, so exactness is not available and not needed.
    ("nn:gaussian", 1e-4),
])
def test_save_restore_round_trip(batch, tmp_path, name, tol):
    from civica.models import registry

    model = registry.build(name, CFG).fit(batch, CFG)
    before = model.predict_quantiles(batch, Q)

    model.save(tmp_path / name.replace(":", "_"))
    restored = registry.build(name, CFG).restore(tmp_path / name.replace(":", "_"), CFG)
    after = restored.predict_quantiles(batch, Q)

    assert after.shape == before.shape
    assert np.abs(after - before).max() <= tol


def test_production_manifest_detects_a_changed_case_table(batch, tmp_path, monkeypatch):
    """A saved model must not be reused against a case table it was not fitted on.

    Case ids are renumbered on every rebuild, so a stale production model would
    silently predict for different wells than the ones it saw. The manifest
    carries the case fingerprint and the config hash precisely to catch that.
    """
    from civica import predict
    from civica.models import registry

    cases, _, _ = predict.training_cases(CFG, "dk_weekly__matched", exclude_odense=True)
    man = predict._manifest(CFG, "dk_weekly__matched", "pooled_shape", cases, True)

    assert man["case_fingerprint"] == registry.case_fingerprint(cases)
    # A different case table must give a different fingerprint.
    assert registry.case_fingerprint(cases.head(len(cases) // 2)) != man["case_fingerprint"]
    # ...and a different config a different hash.
    assert config.load(**{"splits.holdout_radius_km": 25.0}).hash() != man["config_hash"]


def test_every_registered_model_satisfies_the_interface():
    from civica.models import baselines, registry
    from civica.models.nn import heads

    names = (list(baselines.BASELINES)
             + [f"nn:{h}" for h in heads.HEADS]
             + ["sk:ridge"])
    for name in names:
        m = registry.build(name, CFG)
        for method in ("fit", "predict_quantiles", "logpdf", "params",
                       "save", "restore"):
            assert callable(getattr(m, method)), f"{name} lacks {method}"
        assert isinstance(m.name, str) and m.name
