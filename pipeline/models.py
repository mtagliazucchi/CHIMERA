"""Mass-model adapters: map a TOML `[mass]` section to

  (a) the initial CHIMERA mass-model instance used to wire up `population`/
      `hyperlikelihood` (its hyperparameter *values* don't matter -- they
      get overwritten every sampler step via `population.update(**raw)` --
      only its static/architecture choices, e.g. `hidden_sizes`, do),
  (b) the full flattened scalar prior dict tempest actually samples over
      (every array-valued hyperparameter -- NN weights/biases, random-
      features `w_out`/`feature_scales` -- is flattened to one scalar
      prior per element here), and
  (c) an `unpack` method that pops this model's flattened keys back out of
      one sampled flat-parameter dict (in place) and reassembles them into
      the array(s) `mass.update()`/`hyperlikelihood.compute_all()` expect.

Add a new mass model by registering a `MassModelSpec` subclass in
`REGISTRY` -- `run.py` itself never needs to change.
"""
from __future__ import annotations

import jax.numpy as jnp

from CHIMERA.population.mass.paired import (
    bpl_dip_two_peaks,
    bpl_dip_three_peaks,
    nn_density,
    random_features_density,
)
from CHIMERA.population.mass.joint import (
    random_features_joint_density,
    bspline2d_m1m2_density,
)
from CHIMERA.population.mass.bspline_utils import band_indices
# Local-only (gitignored) models: imported from their module path, not from paired/__init__.py
try:
    from CHIMERA.population.mass.paired.bpl_valley_weibull import bpl_valley_weibull
except ModuleNotFoundError:
    bpl_valley_weibull = None
try:
    from CHIMERA.population.mass.paired.bpl_valley_gamma import bpl_valley_gamma
except ModuleNotFoundError:
    bpl_valley_gamma = None

from priors import build_dist


class MassModelSpec:
    """Base class for a mass-model TOML adapter."""

    def __init__(self, cfg: dict, key):
        self.cfg = cfg
        self.key = key

    def build_default(self):
        """Construct the CHIMERA mass-model instance used to wire up
        `population`/`hyperlikelihood`. Its *values* are irrelevant (every
        sampled hyperparameter is overwritten every likelihood call) --
        only its static/architecture arguments matter."""
        raise NotImplementedError

    def priors(self) -> dict:
        """{name: scipy.stats dist} for every hyperparameter this mass
        model owns, including one entry per element of any array-valued
        hyperparameter (flattened)."""
        raise NotImplementedError

    def unpack(self, raw: dict) -> dict:
        """Pop this model's flattened array-element keys out of `raw` (in
        place) and add back the reassembled array(s) under their real
        keyword name(s) (e.g. `Ws`, `bs`, `w_out`, `feature_scales`).
        Default: nothing to reassemble, scalars pass straight through."""
        return raw


def _scalar_priors(cfg: dict, names) -> dict:
    """{name: TOML prior-spec} -> {name: scipy.stats dist} for a fixed list
    of expected scalar hyperparameter names, read from `cfg['priors']`."""
    priors_cfg = cfg.get("priors", {})
    missing = [n for n in names if n not in priors_cfg]
    if missing:
        raise ValueError(f"Missing prior spec(s) for {missing} in [mass.priors]")
    return {n: build_dist(priors_cfg[n]) for n in names}


# ===========================================================================
# bpl_dip_two_peaks / bpl_dip_three_peaks -- plain scalar-hyperparameter
# conditioned/paired models, no array-valued hyperparameters at all.
# ===========================================================================

class BplDipTwoPeaksSpec(MassModelSpec):
    SCALAR_NAMES = [
        "alpha_1", "alpha_2", "beta_bottom", "beta_top",
        "mu_g_low", "sigma_g_low", "mu_g_high", "sigma_g_high",
        "lambda_g", "lambda_1", "bottomsmooth", "topsmooth",
        "leftdip", "rightdip", "leftdipsmooth", "rightdipsmooth",
        "deep", "m_low", "m_high",
    ]

    def build_default(self):
        return bpl_dip_two_peaks()

    def priors(self):
        return _scalar_priors(self.cfg, self.SCALAR_NAMES)


class BplDipThreePeaksSpec(MassModelSpec):
    SCALAR_NAMES = [
        "alpha_1", "alpha_2", "beta_bottom", "beta_top",
        "mu_g1", "sigma_g1", "mu_g2", "sigma_g2", "mu_g3", "sigma_g3",
        "lambda_g", "lambda_1", "lambda_2", "bottomsmooth", "topsmooth",
        "leftdip", "rightdip", "leftdipsmooth", "rightdipsmooth",
        "deep", "m_low", "m_high",
    ]

    def build_default(self):
        return bpl_dip_three_peaks()

    def priors(self):
        return _scalar_priors(self.cfg, self.SCALAR_NAMES)


# ===========================================================================
# bpl_valley_weibull / bpl_valley_gamma -- local-only redesigns of bpl3p
# (smooth Gaussian valley; the second peak is a Weibull or a Gamma
# distribution). Plain scalar hyperparameters.
# ===========================================================================

class BplValleyWeibullSpec(MassModelSpec):
    """20 sampled parameters; peak ordering mu_g1 <= mode(Weibull) <= mu_g3 is
    enforced by the model (pdf = 0 otherwise)."""
    SCALAR_NAMES = [
        "alpha_1", "alpha_2", "beta_bottom", "beta_top",
        "mu_g1", "sigma_g1", "k_w", "lambda_w", "mu_g3", "sigma_g3",
        "lambda_g", "lambda_1", "lambda_2", "bottomsmooth", "topsmooth",
        "m_v", "sigma_v", "deep", "m_low", "m_high",
    ]

    def build_default(self):
        if bpl_valley_weibull is None:
            raise ModuleNotFoundError("bpl_valley_weibull is a local-only model, not in this CHIMERA checkout")
        return bpl_valley_weibull()

    def priors(self):
        return _scalar_priors(self.cfg, self.SCALAR_NAMES)


class BplValleyGammaSpec(MassModelSpec):
    """20 sampled parameters (as bpl_valley_weibull, with the Weibull (k_w, lambda_w)
    replaced by the Gamma shape/scale (k_gam, theta_gam)); peak ordering
    mu_g1 <= mode(Gamma) = (k_gam-1)*theta_gam <= mu_g3 is enforced by the model
    (pdf = 0 otherwise)."""
    SCALAR_NAMES = [
        "alpha_1", "alpha_2", "beta_bottom", "beta_top",
        "mu_g1", "sigma_g1", "k_gam", "theta_gam", "mu_g3", "sigma_g3",
        "lambda_g", "lambda_1", "lambda_2", "bottomsmooth", "topsmooth",
        "m_v", "sigma_v", "deep", "m_low", "m_high",
    ]

    def build_default(self):
        if bpl_valley_gamma is None:
            raise ModuleNotFoundError("bpl_valley_gamma is a local-only model, not in this CHIMERA checkout")
        return bpl_valley_gamma()

    def priors(self):
        return _scalar_priors(self.cfg, self.SCALAR_NAMES)


# ===========================================================================
# nn_density -- whitened parameterization (see CHIMERA's nn.py): every
# weight/bias element is an i.i.d. standard Normal, so no fan-in calibration
# is needed here -- the model itself rescales them from its static
# hidden_prior_mult/target_std_g/bias_prior_scale.
# ===========================================================================

def _w_key(i, r, c): return f"W{i}_{r}_{c}"
def _b_key(i, r):    return f"b{i}_{r}"
def _wout_key(c):    return f"Wout_{c}"

_STANDARD_NORMAL = {"dist": "norm", "loc": 0.0, "scale": 1.0}


class NNDensitySpec(MassModelSpec):

    def __init__(self, cfg, key):
        super().__init__(cfg, key)
        self.input_size = cfg.get("input_size", 1)
        self.hidden_sizes = tuple(cfg["hidden_sizes"])
        self.depth = len(self.hidden_sizes)
        sizes = (self.input_size,) + self.hidden_sizes
        self.w_shapes = [(sizes[i + 1], sizes[i]) for i in range(self.depth)]
        self.b_shapes = [(sizes[i + 1],) for i in range(self.depth)]
        self.break_symmetry = cfg.get("break_symmetry", True)
        self.hidden_prior_mult = cfg.get("hidden_prior_mult", 1.5)
        self.target_std_g = cfg.get("target_std_g", 2.5)
        self.bias_prior_scale = cfg.get("bias_prior_scale", 1.0)

    def build_default(self):
        return nn_density(
            input_size=self.input_size,
            hidden_sizes=self.hidden_sizes,
            break_symmetry=self.break_symmetry,
            hidden_prior_mult=self.hidden_prior_mult,
            target_std_g=self.target_std_g,
            bias_prior_scale=self.bias_prior_scale,
            m_low=self.cfg.get("m_low_fixed", 0.9),
            m_high=self.cfg.get("m_high_fixed", 124.0),
            key=self.key,
        )

    def priors(self):
        scalars = _scalar_priors(self.cfg, ["beta", "m_low", "m_high"])
        layer = {}
        for i in range(self.depth):
            for r in range(self.w_shapes[i][0]):
                for c in range(self.w_shapes[i][1]):
                    layer[_w_key(i, r, c)] = build_dist(_STANDARD_NORMAL)
            for r in range(self.b_shapes[i][0]):
                layer[_b_key(i, r)] = build_dist(_STANDARD_NORMAL)
        out = {_wout_key(c): build_dist(_STANDARD_NORMAL) for c in range(self.hidden_sizes[-1])}
        return {**scalars, **layer, **out}

    def unpack(self, raw: dict) -> dict:
        Ws, bs = [], []
        for i in range(self.depth):
            W_i = jnp.array([
                [raw.pop(_w_key(i, r, c)) for c in range(self.w_shapes[i][1])]
                for r in range(self.w_shapes[i][0])
            ])
            b_i = jnp.array([raw.pop(_b_key(i, r)) for r in range(self.b_shapes[i][0])])
            Ws.append(W_i)
            bs.append(b_i)
        W_out = jnp.array([[raw.pop(_wout_key(c)) for c in range(self.hidden_sizes[-1])]])
        Ws.append(W_out)
        raw["Ws"] = Ws
        raw["bs"] = bs
        return raw


# ===========================================================================
# random_features_density (paired) / random_features_joint_density (2-D,
# native in chirp-mass/mass-ratio) -- share the same w_out/feature_scales
# "blocks" calibration (see random_features_blocks.py, now generalized here)
# and the same `activation` choice ('cos' or 'tanh').
# ===========================================================================

def _wout_i(i):   return f"w_out{i}"
def _scale_i(i):  return f"scale{i + 1}"


class _RandomFeaturesSpecBase(MassModelSpec):
    SCALAR_NAMES: tuple = ()  # set by subclass

    def __init__(self, cfg, key):
        super().__init__(cfg, key)
        self.n_features = cfg.get("n_features", 64)
        self.activation = cfg.get("activation", "cos")
        if self.activation not in ("cos", "tanh"):
            raise ValueError(f"[mass] activation must be 'cos' or 'tanh', got {self.activation!r}")
        self.feature_scales = tuple(cfg.get("feature_scales", (1.0, 0.3, 0.1, 0.03)))
        self.n_scales = len(self.feature_scales)
        self.scale_prior_width = cfg.get("scale_prior_width", 0.2)
        self.target_std_g = cfg.get("target_std_g", 1.2)
        # Same calibration as random_features_blocks.py: pick w_out's prior
        # scale so that g(x) = sum_k w_out_k * phi_k(x) has the target std,
        # given n_features i.i.d.-ish O(1) features.
        self.w_out_prior_scale = self.target_std_g * (2.0 / self.n_features) ** 0.5

    def priors(self):
        scalars = _scalar_priors(self.cfg, self.SCALAR_NAMES)
        # Narrow, non-overlapping log-uniform priors on each lengthscale block.
        scale_priors = {
            _scale_i(i): build_dist({
                "dist": "loguniform",
                "low": s * (1.0 - self.scale_prior_width),
                "high": s * (1.0 + self.scale_prior_width),
            })
            for i, s in enumerate(self.feature_scales)
        }
        w_out_priors = {
            _wout_i(i): build_dist({"dist": "norm", "loc": 0.0, "scale": self.w_out_prior_scale})
            for i in range(self.n_features)
        }
        return {**scalars, **scale_priors, **w_out_priors}

    def unpack(self, raw: dict) -> dict:
        w_out = jnp.array([raw.pop(_wout_i(i)) for i in range(self.n_features)])
        feature_scales = jnp.array([raw.pop(_scale_i(i)) for i in range(self.n_scales)])
        raw["w_out"] = w_out
        raw["feature_scales"] = feature_scales
        return raw


class RandomFeaturesPairedSpec(_RandomFeaturesSpecBase):
    SCALAR_NAMES = ("beta", "m_low", "m_high")

    def build_default(self):
        return random_features_density(
            n_features=self.n_features,
            activation=self.activation,
            feature_scales=self.feature_scales,
            m_low=self.cfg.get("m_low_fixed", 0.9),
            m_high=self.cfg.get("m_high_fixed", 124.0),
            key=self.key,
        )


class RandomFeaturesJointSpec(_RandomFeaturesSpecBase):
    SCALAR_NAMES = ("mc_low", "mc_high", "q_low")

    def build_default(self):
        return random_features_joint_density(
            n_features=self.n_features,
            activation=self.activation,
            feature_scales=self.feature_scales,
            mc_grid_res=self.cfg.get("mc_grid_res", 800),
            q_grid_res=self.cfg.get("q_grid_res", 800),
            key=self.key,
        )


# ===========================================================================
# bspline2d_m1m2_density (2-D, native directly in m1/m2) -- the dense
# tensor-product "exp-link B-spline" model: every coefficient is an i.i.d.
# standard Normal (whitened), exactly like nn_density's Ws/bs -- the
# exp-link already guarantees positivity, so there is nothing to
# fan-in-calibrate here.
# ===========================================================================

def _coef_matrix_key(i, j): return f"c_{i}_{j}"


class BSpline2DM1M2Spec(MassModelSpec):
    """Dense tensor-product B-spline joint model, native directly in
    (m1, m2), with a shared m_min/m_max and an exp-link density (see
    `bspline2d_m1m2_density`'s docstring). A single shared n_basis/degree/
    knot_spacing basis is reused for both axes, so naively `coeffs` would
    be a square (n_basis, n_basis) matrix -- but entries with `j > i +
    degree` are *exactly* non-physical (zero gradient w.r.t. the
    likelihood everywhere -- a direct consequence of B-spline compact
    support when both axes share one basis, see
    `CHIMERA.population.mass.bspline_utils.band_mask`'s docstring), so
    only that live band is registered/sampled here, via `band_indices`;
    `bspline2d_m1m2_density` itself reconstructs the full dense matrix
    (zero-filling the rest) before evaluating h.

    Every live-band `coeffs` element gets the *same* prior family/scale --
    there's no per-element identity (unlike `nn_density`'s per-layer
    `hidden_prior_mult`) to calibrate against, so one shared knob is all
    there is to expose:

    - `coeffs_prior` ('norm' or 'uniform', default 'norm'): 'norm' keeps
      the original whitened-weights behaviour, each element i.i.d.
      N(0, coeffs_prior_scale); 'uniform' instead draws each element i.i.d.
      from Uniform(-coeffs_prior_scale, +coeffs_prior_scale). Either way
      the prior stays zero-centred and symmetric -- there's no physical
      reason to prefer positive or negative h locally, since only
      differences between h values (not their sign) matter for the
      exp-link density.
    - `coeffs_prior_scale` (float, default 1.0): the N(0, scale) std for
      'norm', or the uniform half-width for 'uniform'. Larger values let
      the spline represent sharper/more-detailed mass-function features at
      the cost of a less-regularised (prior-dominated-until-the-data-says-
      otherwise) posterior; see `bspline2d_m1m2_density`'s docstring for
      why no fan-in-style rescaling (as in `nn_density`) is needed here --
      the exp-link already guarantees positivity regardless of scale.
    """

    SCALAR_NAMES = ("m_min", "m_max")

    def __init__(self, cfg, key):
        super().__init__(cfg, key)
        self.n_basis = cfg.get("n_basis", 12)
        self.degree = cfg.get("degree", 3)
        self.knot_spacing = cfg.get("knot_spacing", "log")
        self.spline_grid_res = cfg.get("spline_grid_res", 1000)
        self.coeffs_prior = cfg.get("coeffs_prior", "norm")
        self.coeffs_prior_scale = cfg.get("coeffs_prior_scale", 1.0)
        if self.coeffs_prior not in ("norm", "uniform"):
            raise ValueError(
                f"[mass] coeffs_prior must be 'norm' or 'uniform', "
                f"got {self.coeffs_prior!r}"
            )
        # Fixed order shared by priors()/unpack() -- both must agree on
        # what the k-th element of the flat coeffs vector means.
        self._row_idx, self._col_idx = band_indices(self.n_basis, self.degree)

    def build_default(self):
        return bspline2d_m1m2_density(
            n_basis=self.n_basis,
            degree=self.degree,
            knot_spacing=self.knot_spacing,
            spline_grid_res=self.spline_grid_res,
            m_grid_res=self.cfg.get("m_grid_res", 800),
            key=self.key,
        )

    def _coeffs_dist_spec(self):
        """One shared {dist: ...} spec for every live-band coeffs element,
        built from `coeffs_prior`/`coeffs_prior_scale` -- see class
        docstring. Zero-centred and symmetric either way."""
        s = self.coeffs_prior_scale
        if self.coeffs_prior == "norm":
            return {"dist": "norm", "loc": 0.0, "scale": s}
        return {"dist": "uniform", "low": -s, "high": s}

    def priors(self):
        scalars = _scalar_priors(self.cfg, self.SCALAR_NAMES)
        coeffs_spec = self._coeffs_dist_spec()
        coeffs = {
            _coef_matrix_key(i, j): build_dist(coeffs_spec)
            for i, j in zip(self._row_idx.tolist(), self._col_idx.tolist())
        }
        return {**scalars, **coeffs}

    def unpack(self, raw: dict) -> dict:
        coeffs = jnp.array([
            raw.pop(_coef_matrix_key(i, j))
            for i, j in zip(self._row_idx.tolist(), self._col_idx.tolist())
        ])
        raw["coeffs"] = coeffs
        return raw


REGISTRY = {
    "bpl_dip_two_peaks": BplDipTwoPeaksSpec,
    "bpl_dip_three_peaks": BplDipThreePeaksSpec,
    "bpl_valley_weibull": BplValleyWeibullSpec,
    "bpl_valley_gamma": BplValleyGammaSpec,
    "nn_density": NNDensitySpec,
    "random_features_paired": RandomFeaturesPairedSpec,
    "random_features_joint": RandomFeaturesJointSpec,
    "bspline2d_m1m2": BSpline2DM1M2Spec,
}


def build_mass_spec(cfg: dict, key) -> MassModelSpec:
    try:
        kind = cfg["type"]
    except KeyError:
        raise ValueError("[mass] is missing its 'type' key (see models.py REGISTRY).")
    try:
        cls = REGISTRY[kind]
    except KeyError:
        raise ValueError(f"Unknown [mass] type {kind!r}; supported: {sorted(REGISTRY)}")
    return cls(cfg, key)
