"""Shared base class for zero-density (A) and zero-density energy (A*) estimates."""

from functions import Interval, RationalFunction as RF


class Zero_Density_Estimate_Base:
    """
    A bound f(x) on a density exponent, valid for x = sigma in an Interval.

    The expression `expr` is parsed lazily into `bound` (a RationalFunction).
    Subclasses set `symbol`, the name of the bounded quantity.
    """

    symbol: str

    def __init__(self, expr: str, interval: Interval):
        if not isinstance(expr, str):
            raise ValueError("Parameter expr must be of type string")
        if not isinstance(interval, Interval):
            raise ValueError("Parameter interval must be of type Interval")
        self.expr = expr
        self.interval = interval
        self.bound = None  # computed on demand

    def __repr__(self):
        return f"{self.symbol}(x) \\leq {self.expr} on {self.interval}"

    def _ensure_bound_is_computed(self):
        if self.bound is None:
            self.bound = RF.parse(self.expr)

    def at(self, sigma):
        """Evaluate the bound at sigma, which must lie in the interval."""
        if not self.interval.contains(sigma):
            raise ValueError(f"Sigma value {sigma} is out of bounds {self.interval}")
        self._ensure_bound_is_computed()
        return self.bound.at(sigma)

    @classmethod
    def from_rational_func(cls, rf: RF, interval: Interval):
        """Construct an instance of `cls` directly from a RationalFunction."""
        if not isinstance(rf, RF):
            raise ValueError("Parameter rf must be of type RationalFunction")
        estimate = cls(str(rf), interval)
        estimate.bound = rf
        return estimate
