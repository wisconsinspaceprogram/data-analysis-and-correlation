"""Cold flow (water) predictions from the WISP system model.

The system model (https://github.com/wisconsinspaceprogram/system-model) is a git submodule in
external/system-model. This module runs its test-stand network (bottle -> regulator -> press lines
-> tank ullages -> feed lines -> venturis -> main valves -> injector) with water in both legs and the
nozzle off, so the injector holes discharge straight to ambient. Valves open and close on a timeline
taken from the test data. The physics is the model's: nothing here changes it. The only changes are
the inputs (water, the stand's bottle, setpoint and fill levels for the test) and, when asked, the
calibration factors below, applied to the model's own elements.

Calibration (all optional, 1 / 0 = the model as it is):
  injector Cd scale    multiplies the Cd of each leg's injector holes (IPA: core and film)
  extra K upstream     added to the tank exit loss (tank -> venturi inlet), on the feed tube velocity
  extra K downstream   added to the line from the main valve to the injector, on the feed tube velocity
  regulator droop      outlet droop proportional to the actual N2 volume flow out of the regulator [psi per L/s at the
                       setpoint pressure and 300 K], in place of the model's Aqua 873 chart droop. The cold flows of
                       10-24-26 fit this form at every setpoint (230-490 psig) with one number; a droop per kg/s
                       of gas would need a different number at each setpoint.
"""

import math
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SYSTEM_MODEL = ROOT / "external" / "system-model"
PSI = 6894.757293168
P_ATM = 101325.0
WATER_RHO = 998.0
WATER_MU = 1.0e-3
WATER_P_VAP = 2.34e3
LEGS = ("lox", "ipa")
CLOSED = 1e-4               # open fraction of a closed valve (as in the model's hotfire sequence)


class ModelUnavailable(RuntimeError):
    pass


def psig(p):
    return p * PSI + P_ATM


def to_psig(pa):
    return (np.asarray(pa) - P_ATM) / PSI


def _import_model():
    """Put the system model on the import path (after this app's own packages) and import what's needed"""
    if not (SYSTEM_MODEL / "model" / "stand.py").exists():
        raise ModelUnavailable(
            "The system model isn't in external/system-model. Run  git submodule update --init  in the repo folder.")
    path = str(SYSTEM_MODEL)
    if path not in sys.path:
        sys.path.append(path)
    try:
        from config import stand as stand_cfg
        from config.engines import ENGINES
        from config.specs import CopvSpec
        from model import stand as stand_model
        from model.blowdown import Blowdown
        from model.system import PROPS
        from physics.fluids import Liquid
        from solver.network import SolveError
    except ImportError as e:
        raise ModelUnavailable(f"Couldn't import the system model from {SYSTEM_MODEL}: {e}") from e
    return SimpleNamespace(stand_cfg=stand_cfg, ENGINES=ENGINES, CopvSpec=CopvSpec, stand=stand_model,
                           Blowdown=Blowdown, PROPS=PROPS, Liquid=Liquid, SolveError=SolveError)


def model_version():
    import subprocess
    head = SYSTEM_MODEL / ".git"
    try:
        out = subprocess.run(["git", "-C", str(SYSTEM_MODEL), "log", "-1", "--format=%h %cs"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown" if head.exists() else "not checked out"


@dataclass
class Calibration:
    lox_injector_cd: float = 1.0
    ipa_injector_cd: float = 1.0
    lox_k_up: float = 0.0
    ipa_k_up: float = 0.0
    lox_k_down: float = 0.0
    ipa_k_down: float = 0.0
    regulator_droop: float = 0.0        # 0 = the model's flow-chart droop; else in the units of regulator_droop_form
    regulator_droop_form: str = "volume"    # volume: psi per L/s of N2 at the setpoint; mass: psi per g/s;
                                            # chart: the Aqua 873 chart's quadratic droop, this fraction of the
                                            # setpoint at the chart's maximum flow (the chart itself is 0.10)
    lox_tank_l: float = 30.5            # LOX tank volume [L] for the hotfire, from the 10-24-26 blowdowns; it is
                                        # a measured volume, so the uncalibrated model uses it too. 0 = the
                                        # model's own (also 30.5 L since the model took the calibration)

    @property
    def is_nominal(self):
        return self == Calibration()


@dataclass
class ColdFlowSetup:
    """One cold flow test for the model. Pressures in psig, volumes in litres, times in s (test time)."""
    events: list                        # [(t, "open"/"close", "LOX press"/"IPA press"/"LOX main"/"IPA main")]
    t_start: float
    t_end: float
    setpoint_psig: float                # regulator lock-up with the bottle at bottle_psig
    bottle_psig: float = 2265.0
    bottle_volume_l: float = 44.0
    bottle_temperature: float = 300.0
    lox_fill: float = 2 / 3             # fraction of the tank volume that is water
    ipa_fill: float = 0.9
    lox_tank_psig: float = 0.0          # at t_start
    ipa_tank_psig: float = 0.0
    lox_tank_l: float = 30.5           # from the 10-24-26 blowdowns; the model's own figure is 45
    ipa_tank_l: float = 14.0
    engine: str = "Flamingo-2"          # the injector
    calibration: Calibration = field(default_factory=Calibration)


@dataclass
class ColdFlowPrediction:
    t: np.ndarray
    channels: dict                      # name -> array: psig for pressures, kg/s for flows, lbf for force
    end_reason: str
    notes: list


def water(m):
    return m.Liquid("Water", rho=WATER_RHO, mu=WATER_MU, p_vap=WATER_P_VAP)


def design_spec(m=None):
    """The model's StandSpec with its design values. The system model now carries the 10-24-26 cold-flow
    calibration as its stand default; Calibration here is applied on top of the design values, so it starts
    from StandCalibration.none(). CALIBRATED on the design values reproduces the model's calibrated stand."""
    m = m or _import_model()
    return replace(m.stand_cfg.StandSpec(), calibration=m.stand_cfg.StandCalibration.none())


def build(setup, m=None):
    """The model's stand network for this test, with water, the nozzle off and the calibration applied"""
    m = m or _import_model()
    engine = m.ENGINES[setup.engine]
    spec = replace(design_spec(m), bottle_volume=setup.bottle_volume_l * 1e-3,
                   bottle_pressure=psig(setup.bottle_psig), bottle_temperature=setup.bottle_temperature,
                   regulator_setpoint=psig(setup.setpoint_psig), lox_tank_volume=setup.lox_tank_l * 1e-3,
                   ipa_tank_volume=setup.ipa_tank_l * 1e-3, lox_fill=setup.lox_fill, ipa_fill=setup.ipa_fill)
    cfg = m.stand_cfg.stand_config(engine, spec)
    cfg.fluids.lox = cfg.fluids.ipa = water(m)
    # the bottle starts full: the pressurization is part of the run (stand_config takes the pre-press off)
    cfg.copv = m.CopvSpec(volume=spec.bottle_volume, temperature=spec.bottle_temperature,
                          pressure=spec.bottle_pressure)
    c = setup.calibration
    inj = cfg.injector
    inj.ox_cd *= c.lox_injector_cd
    inj.fuel_cd *= c.ipa_injector_cd
    inj.film_cd *= c.ipa_injector_cd
    for p in LEGS:
        tank = getattr(cfg, f"{p}_tank")
        tank.load = getattr(spec, f"{p}_tank_volume") * getattr(setup, f"{p}_fill") * WATER_RHO
    system = m.stand.StandSystem(cfg, None, engine.throat_area())
    system.nozzle.lit = False           # no nozzle: the chamber node is ambient
    droop = droop_for(c, cfg.fluids.pressurant.R, m)
    if droop is not None:
        system.regulator.droop = droop
    net = system.net
    for p in LEGS:
        net.element(f"{p}_tank_exit").K += getattr(c, f"{p}_k_up")
        line = net.element(f"{p}_line_valve_injector")
        line.K_fittings += getattr(c, f"{p}_k_down")
    return cfg, system


class MassFlowDroop:
    """Regulator droop callable: psi_per_gps x the N2 mass flow [g/s]"""

    def __init__(self, psi_per_gps):
        self.psi_per_gps = psi_per_gps

    def __call__(self, p_in, mdot, p_set):
        return self.psi_per_gps * max(mdot, 0.0) * 1e3 * PSI


def droop_for(c, gas_r, m=None):
    """The regulator droop callable for a calibration, or None to keep the model's chart droop"""
    if not c.regulator_droop:
        return None
    if c.regulator_droop_form == "mass":
        return MassFlowDroop(c.regulator_droop)
    if c.regulator_droop_form == "chart":
        m = m or _import_model()
        from physics.regulator_charts import Aqua873Droop
        return Aqua873Droop(drop_at_qmax=c.regulator_droop)
    return VolumeFlowDroop(c.regulator_droop, gas_r)


class VolumeFlowDroop:
    """Regulator droop callable (physics.elements.Regulator): psi_per_lps x the outlet volume flow [L/s], with the
    gas at the setpoint pressure and 300 K"""
    T_REF = 300.0

    def __init__(self, psi_per_lps, gas_r):
        self.psi_per_lps, self.gas_r = psi_per_lps, gas_r

    def __call__(self, p_in, mdot, p_set):
        litres_per_s = max(mdot, 0.0) * self.gas_r * self.T_REF / p_set * 1e3
        return self.psi_per_lps * litres_per_s * PSI


class ColdFlow:
    """Integrates the bottle and ullage states through the valve timeline (model.blowdown.Blowdown physics)"""

    def __init__(self, setup):
        self.m = m = _import_model()
        self.setup = setup
        self.cfg, self.system = build(setup, m)
        self.net, self.gas = self.system.net, self.cfg.fluids.pressurant
        self.bc: Any = m.stand.BoundaryConditions({"copv": self.cfg.copv.pressure, "ambient": P_ATM},
                                             self.cfg.copv.temperature, self.cfg.ops.accel) \
            if hasattr(m.stand, "BoundaryConditions") else None
        loads = {p: self.system.tank(p).load for p in LEGS}
        self.design = SimpleNamespace(cfg=self.cfg, system=self.system, loads=loads,
                                      regulator_setpoint=self.cfg.press.regulator_setpoint,
                                      ullage_pressure={p: psig(getattr(setup, f"{p}_tank_psig")) for p in LEGS})
        self.x, self.n_solves = None, 0
        self.valves = {}

    # Blowdown supplies initial_state, _apply, rhs and _history; these use self.design, self.system, self.net,
    # self.gas, self.bc and solve_network
    # (_bind_blowdown copies them in; None until then)
    initial_state: Any = None
    _apply: Any = None
    rhs: Any = None
    _history: Any = None

    def set_valves(self, state):
        """state: {"LOX press": bool, ...}"""
        self.valves = dict(state)
        for p in LEGS:
            for kind in ("press", "main"):
                is_open = state.get(f"{p.upper()} {kind}", False)
                self.net.element(f"{p}_{kind}_valve").open_fraction = 1.0 if is_open else CLOSED
        self.x = None

    def _guess(self, tanks):
        pu = {p: tanks[p][4] for p in LEGS}
        s = self.system
        flowing = {p: self.valves.get(f"{p.upper()} main", False) for p in LEGS}
        m_liq = {p: (1.0 if flowing[p] else 1e-3) for p in LEGS}
        m_gas = {p: max(pu[p] * m_liq[p] / WATER_RHO / (self.gas.R * self.bc.T_gas), 1e-4) for p in LEGS}
        p_hint, m_hint = s.hints(P_ATM, s.regulator.set_pressure, pu, m_liq, m_gas, 0.12 * m_liq["ipa"])
        for p in LEGS:
            if not flowing[p]:
                p_hint[f"{p}_manifold"] = p_hint[f"{p}_main_out"] = P_ATM
                p_hint[f"{p}_main_in"] = p_hint[f"{p}_venturi_in"] = pu[p]
        return p_hint, m_hint

    def solve_network(self, y):
        tanks = self._apply(y)
        self.n_solves += 1
        starts = [None] if self.x is None else [self.x, None]
        tries = [(x0, tol) for tol in (1e-9, 1e-6) for x0 in starts]
        sol = None
        for k, (x0, tol) in enumerate(tries):
            try:
                p_hint, m_hint = self._guess(tanks) if x0 is None else (None, None)
                sol = self.net.solve(self.bc, x0, p_hint=p_hint, m_hint=m_hint, tol=tol,
                                     maxiter=200 if x0 is None else 60)
                break
            except self.m.SolveError:
                if k == len(tries) - 1:
                    raise
        assert sol is not None
        self.x = sol.x
        return sol, tanks

    def run(self, dt_out=0.05, max_step_flow=0.02, max_step_quiet=0.25, cancelled=lambda: False):
        from scipy.integrate import solve_ivp
        su = self.setup
        segments = timeline_segments(su.events, su.t_start, su.t_end)
        y = self.initial_state()
        depletion = []
        for i, p in enumerate(LEGS):
            m_min = 1e-3 * self.design.loads[p]

            def f(t, y, i=i, m_min=m_min):
                return y[2 + 3 * i] - m_min
            setattr(f, "terminal", True)
            setattr(f, "direction", -1)
            depletion.append(f)
        ts, rows, notes, empty = [], [], [], set()
        queue = list(segments)
        while queue:
            t0, t1, state = queue.pop(0)
            if cancelled():
                raise RuntimeError("cancelled")
            state = {k: (v and not (k.endswith("main") and k.split()[0].lower() in empty)) for k, v in state.items()}
            self.set_valves(state)
            flowing = state.get("LOX main") or state.get("IPA main")
            live = [f for p, f in zip(LEGS, depletion) if p not in empty]
            out = solve_ivp(self.rhs, (t0, t1), y, method="RK45",
                            max_step=max_step_flow if flowing else max_step_quiet, rtol=1e-6,
                            atol=np.abs(y) * 1e-8 + 1e-10, events=live, dense_output=True)
            if not out.success:
                raise RuntimeError(f"model integration failed at t = {out.t[-1]:.2f} s: {out.message}")
            n = max(int(round((out.t[-1] - t0) / dt_out)), 1)
            t = np.linspace(t0, out.t[-1], n + 1)
            self.x = None
            rows.append(self._history(t, out.sol))
            ts.append(t)
            y = out.y[:, -1]
            done = [p for p, te in zip([p for p in LEGS if p not in empty], out.t_events) if len(te)]
            if done:
                # gas blowing through an empty tank isn't modeled: that leg's main valve is shut from here on
                empty.update(done)
                notes.append(f"{'/'.join(d.upper() for d in done)} tank ran out of water at t = {out.t[-1]:.1f} s; "
                             f"the model shuts its main valve there (gas blow-through isn't modeled)")
                if out.t[-1] < t1 - 1e-6:
                    queue.insert(0, (out.t[-1] + 1e-6, t1, state))
        reason = "; ".join(notes) if notes else "the model ran to the end of the timeline"
        data = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
        t = np.concatenate(ts)
        return ColdFlowPrediction(t, self._channels(data), reason, [])

    def _channels(self, d):
        """Predicted readings where the stand has sensors (line PTs read static pressure)"""
        out = {}
        s = self.system
        for p in LEGS:
            P = p.upper()
            v = self.net.element(f"{p}_venturi")
            mdot = d[f"mdot:{p}_tank_exit"]
            a_in = math.pi / 4 * v.inlet_d ** 2
            head = mdot ** 2 / (2 * WATER_RHO * a_in ** 2)
            inlet = d[f"p:{p}_venturi_in"] - head
            out[f"{P} tank"] = to_psig(d[f"p:{p}_ullage"])
            out[f"{P} venturi inlet"] = to_psig(inlet)
            out[f"{P} venturi throat"] = to_psig(inlet - v.R_measured * mdot * np.abs(mdot) / (2 * WATER_RHO))
            out[f"{P} venturi outlet"] = to_psig(d[f"p:{p}_main_in"] - head)
            out[f"{P} manifold"] = to_psig(d[f"p:{p}_manifold"])
            out[f"{P} flow"] = mdot
            out[f"{P} water left"] = d[f"m_liquid:{p}"]
        # force of the water jets on the injector (and so the load cell): mdot x jet velocity, axial
        force = 0.0
        for p, elems in (("lox", ("lox_injector",)), ("ipa", ("ipa_injector_core", "ipa_injector_film"))):
            dp = np.clip(d[f"p:{p}_manifold"] - P_ATM, 0, None)
            v_jet = np.sqrt(2 * dp / WATER_RHO)
            force = force + sum(d[f"mdot:{e}"] for e in elems) * v_jet
        out["Jet force"] = force / 4.4482216152605
        out["Bottle"] = to_psig(d["p:copv"])
        out["Regulator outlet"] = to_psig(d["p:reg_out"])
        return out


def _bind_blowdown():
    m = _import_model()
    for name in ("initial_state", "_apply", "rhs", "_history"):
        setattr(ColdFlow, name, getattr(m.Blowdown, name))
    if not hasattr(m.stand, "BoundaryConditions"):
        from solver.network import BoundaryConditions
        m.stand.BoundaryConditions = BoundaryConditions


VALVES = ("LOX press", "IPA press", "LOX main", "IPA main")


def timeline_segments(events, t_start, t_end):
    """[(t0, t1, valve state)] between t_start and t_end. Events before t_start set the starting state."""
    state = {v: False for v in VALVES}
    cuts = []
    for t, action, valve in sorted(events, key=lambda e: e[0]):
        if valve not in VALVES or action not in ("open", "close"):
            raise ValueError(f"unknown event: {action} {valve}")
        if t <= t_start:
            state[valve] = action == "open"
        elif t < t_end:
            cuts.append((t, valve, action == "open"))
    out, t0 = [], t_start
    for t, valve, is_open in cuts:
        if t > t0:
            out.append((t0, t, dict(state)))
            t0 = t
        state[valve] = is_open
    out.append((t0, t_end, dict(state)))
    return [s for s in out if s[1] - s[0] > 1e-6]


def predict(setup, **kw):
    _bind_blowdown()
    return ColdFlow(setup).run(**kw)


# ---------------------------------------------------------------- hotfire with the same calibration
def apply_calibration(system, c):
    """The calibration on a system the model built itself (the hotfire stand network). None leaves it as it is."""
    if c is None:
        return
    net = system.net
    net.element("lox_injector").cda *= c.lox_injector_cd
    for name in ("ipa_injector_core", "ipa_injector_film"):
        net.element(name).cda *= c.ipa_injector_cd
    for p in LEGS:
        net.element(f"{p}_tank_exit").K += getattr(c, f"{p}_k_up")
        net.element(f"{p}_line_valve_injector").K_fittings += getattr(c, f"{p}_k_down")
    droop = droop_for(c, system.cfg.fluids.pressurant.R)
    if droop is not None:
        system.regulator.droop = droop


def run_hotfire(setpoint_psig, calibration, burn_time=7.0, engine="Flamingo-2"):
    """The model's stand hotfire (model/stand.py) at this regulator setpoint, with the calibration. Returns
    (HotfireResult, stats dict in SI)"""
    m = _import_model()
    spec = replace(design_spec(m), regulator_setpoint=psig(setpoint_psig))
    if calibration is not None and calibration.lox_tank_l:
        spec = replace(spec, lox_tank_volume=calibration.lox_tank_l * 1e-3)
    test = m.stand_cfg.HotfireTest(f"{burn_time:g} s burn", burn_time)
    sim = m.stand.Hotfire(m.ENGINES[engine], test, spec)
    apply_calibration(sim.system, calibration)
    r = sim.run()
    return r, m.stand.stats(r)


def hotfire_setpoint(target_pc_psig, calibration, burn_time=7.0, engine="Flamingo-2", lo=300.0, hi=1500.0,
                     tol_psi=2.0, cancelled=lambda: False):
    """Regulator setpoint [psig] that gives a mean chamber pressure of target_pc_psig over the burn, and the run
    at that setpoint. Secant steps on Pc(setpoint), which is close to a straight line."""
    tried = {}

    def pc(sp):
        if cancelled():
            raise RuntimeError("cancelled")
        r, s = run_hotfire(sp, calibration, burn_time, engine)
        tried[sp] = (r, s)
        return float(to_psig(s["pc_mean"]))

    a, b = 600.0, 750.0
    fa, fb = pc(a) - target_pc_psig, pc(b) - target_pc_psig
    for _ in range(8):
        if abs(fb) < tol_psi or fb == fa:
            break
        c = min(max(b - fb * (b - a) / (fb - fa), lo), hi)
        a, fa = b, fb
        b, fb = c, pc(c) - target_pc_psig
    r, s = tried[b]
    return b, r, s, sorted((sp, float(to_psig(v[1]["pc_mean"]))) for sp, v in tried.items())


# ---------------------------------------------------------------- the model's own losses, for calibrating against
UPSTREAM = {"lox": ("lox_tank_exit", "lox_fill_tee", "lox_line_tank_valve", "lox_tc_tee"),
            "ipa": ("ipa_tank_exit", "ipa_line_tank_valve", "ipa_fill_tee", "ipa_tc_tee")}
DOWNSTREAM = {p: (f"{p}_venturi", f"{p}_main_valve", f"{p}_line_valve_injector") for p in LEGS}
INJECTOR = {"lox": ("lox_injector",), "ipa": ("ipa_injector_core", "ipa_injector_film")}


def nominal_losses(engine="Flamingo-2"):
    """The uncalibrated model's numbers the cold flow measures, as functions of the water flow [kg/s]:
    {leg: dict(cda=injector CdA [m^2], k_up=tank -> venturi inlet static, k_down=venturi inlet static -> manifold)}.
    K values are on the feed tube velocity, like the analysis's. The liquid head in the tank is left out."""
    m = _import_model()
    from physics.elements import FlowContext
    setup = ColdFlowSetup(events=[], t_start=0.0, t_end=1.0, setpoint_psig=100.0, engine=engine)
    cfg, system = build(setup, m)
    net = system.net
    ctx = FlowContext(300.0, 9.80665, lambda name: 0.0)
    a_tube = math.pi / 4 * cfg.lox_feed.tank_to_valve.diameter ** 2
    out = {}
    for p in LEGS:
        a_in = math.pi / 4 * net.element(f"{p}_venturi").inlet_d ** 2

        def k(names, sign_head, mdot, p=p, a_in=a_in):
            q = mdot ** 2 / (2 * WATER_RHO * a_tube ** 2)
            head = mdot ** 2 / (2 * WATER_RHO * a_in ** 2)
            return (sum(net.element(n).dp(0.0, 0.0, mdot, ctx) for n in names) + sign_head * head) / q
        out[p] = dict(cda=sum(net.element(n).cda for n in INJECTOR[p]),
                      k_up=lambda mdot, k=k, p=p: k(UPSTREAM[p], +1, mdot),
                      k_down=lambda mdot, k=k, p=p: k(DOWNSTREAM[p], -1, mdot),
                      tube_d=cfg.lox_feed.tank_to_valve.diameter)
    return out
