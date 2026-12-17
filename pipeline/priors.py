"""Prior-specification helpers: turn plain TOML dicts into scipy.stats frozen
distributions, and assemble a `prior_transform` callable (tempest/nested-
sampling style: unit-cube -> physical) from an ordered {name: dist} mapping.

A prior spec in TOML looks like one of:

    H0 = {dist = "uniform", low = 10.0, high = 200.0}
    bottomsmooth = {dist = "loguniform", low = 0.01, high = 1.0}
    lambda_1 = {dist = "beta", alpha = 1, beta = 2, low = 0.0, high = 1.0}
    w_out3 = {dist = "norm", loc = 0.0, scale = 0.21}

See `DIST_BUILDERS` for the full set of supported `dist` names.
"""
from __future__ import annotations

import numpy as np
import scipy.stats


def _uniform(low, high):
    return scipy.stats.uniform(loc=low, scale=high - low)


def _loguniform(low, high):
    return scipy.stats.loguniform(a=low, b=high)


def _norm(loc=0.0, scale=1.0):
    return scipy.stats.norm(loc=loc, scale=scale)


def _truncnorm(loc, scale, low, high):
    return scipy.stats.truncnorm(low, high, loc=loc, scale=scale)


def _beta(alpha, beta, low=0.0, high=1.0):
    return scipy.stats.beta(alpha, beta, loc=low, scale=high - low)


DIST_BUILDERS = {
    "uniform": _uniform,
    "loguniform": _loguniform,
    "norm": _norm,
    "truncnorm": _truncnorm,
    "beta": _beta,
}


def build_dist(spec: dict):
    """One TOML prior-spec dict -> a frozen scipy.stats distribution."""
    spec = dict(spec)
    try:
        kind = spec.pop("dist")
    except KeyError:
        raise ValueError(f"Prior spec {spec!r} is missing its 'dist' key.")
    try:
        builder = DIST_BUILDERS[kind]
    except KeyError:
        raise ValueError(f"Unknown prior dist {kind!r}; supported: {sorted(DIST_BUILDERS)}")
    try:
        return builder(**spec)
    except TypeError as exc:
        raise ValueError(f"Bad arguments for dist={kind!r}: {spec} ({exc})") from exc


def build_priors(spec_dict: dict) -> dict:
    """{name: TOML prior-spec dict} -> {name: frozen scipy.stats distribution},
    preserving the TOML table's own (insertion) order."""
    return {name: build_dist(spec) for name, spec in spec_dict.items()}


class PriorSet:
    """An ordered collection of named 1-D priors, with a ready-to-use
    `prior_transform` for `tempest.Sampler`.

    Parameter order is fixed by insertion order into `priors` and is what
    everything downstream (``params_keys``, ``prior_transform``, the flat
    parameter array tempest samples, ``samples_dict``, ...) agrees on.
    """

    def __init__(self, priors: dict):
        self.priors = dict(priors)
        self.params_keys = list(self.priors.keys())
        self.n_dim = len(self.params_keys)
        self._dists = [self.priors[k] for k in self.params_keys]

    def prior_transform(self, u):
        return np.array([dist.ppf(u[i]) for i, dist in enumerate(self._dists)])

    def rvs(self, size=1, random_state=None):
        """Draw `size` samples per parameter, as a dict {name: array}."""
        return {
            k: dist.rvs(size=size, random_state=random_state)
            for k, dist in self.priors.items()
        }
