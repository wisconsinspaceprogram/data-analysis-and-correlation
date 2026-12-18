"""The engines hotfire data can come from, with the geometry the performance numbers need.

From the system-model repo (config/engines.py), December 2026. Flamingo-1 has the same geometry as
Flamingo-2 except for a chamber 0.25 in longer, which changes neither the throat nor the contraction ratio.
"""

import math
from dataclasses import dataclass

M_PER_IN = 0.0254


@dataclass(frozen=True)
class Engine:
    name: str
    throat_d_in: float
    chamber_d_in: float
    expansion_ratio: float
    model_eta_cstar: float | None = None    # what system-model assumes, for comparison
    notes: str = ""
    # Injector, for splitting the measured IPA flow into core and film (same manifold pressure, so the
    # split follows the CdA ratio). From system-model's InjectorSpec.
    fuel_holes: int = 24
    fuel_hole_d_m: float = 1.85e-3
    fuel_cd: float = 0.58
    film_holes: int = 42
    film_hole_d_m: float = 0.51e-3
    film_cd: float = 0.58

    @property
    def throat_area(self):
        """[m^2]"""
        return math.pi / 4 * (self.throat_d_in * M_PER_IN) ** 2

    @property
    def contraction_ratio(self):
        return (self.chamber_d_in / self.throat_d_in) ** 2

    @property
    def film_fraction(self):
        """Film flow / total IPA flow"""
        core = self.fuel_holes * self.fuel_cd * self.fuel_hole_d_m ** 2
        film = self.film_holes * self.film_cd * self.film_hole_d_m ** 2
        return film / (core + film)


FLAMINGO_2 = Engine("Flamingo-2", throat_d_in=1.314, chamber_d_in=3.5, expansion_ratio=5.0, model_eta_cstar=0.82,
                    notes="LOX/IPA, film cooled. Design ~500 psig, ~1000 lbf.")
FLAMINGO_1 = Engine("Flamingo-1", throat_d_in=1.314, chamber_d_in=3.5, expansion_ratio=5.0,
                    notes="Same as Flamingo-2 but with a chamber 0.25 in longer. Fired 3-29-26.")

ENGINES = {e.name: e for e in (FLAMINGO_1, FLAMINGO_2)}
DEFAULT_ENGINE = FLAMINGO_2.name
