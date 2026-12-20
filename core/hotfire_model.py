"""The system model against a hotfire.

Two comparisons, both on the model's stand hotfire (external/system-model, model/stand.py) with today's
sequence (IPA lead) and the chosen calibration:

- run_stand: the whole stand, from the bottle through the regulator and tanks to the chamber, at the burn's
  regulator lock-up and length. Tank pressures are a model output here, so this tests the press side.
- feed_from_tanks: the liquid network alone, solved at the measured burn-mean tank pressures. This takes the
  bottle, regulator and press lines out and tests the feed side (lines, venturis, injector, c*).

Everything runs locally: the model is a git submodule and its CEA tables are cached in external/system-model.
"""

from dataclasses import replace

import numpy as np

from core import coldflow_model as cm

PSI, P_ATM = cm.PSI, cm.P_ATM
LBF = 4.44822162

# analysis channel key -> model result key
CHANNELS = {
    "chamber": "p:chamber", "lox_tank": "p:lox_ullage", "ipa_tank": "p:ipa_ullage",
    "venturi_inlet": "pt:LOX venturi inlet", "venturi_throat": "pt:LOX venturi throat",
    "ipa_venturi_inlet": "pt:IPA venturi inlet", "ipa_venturi_throat": "pt:IPA venturi throat",
    "lox_manifold": "pt:LOX manifold", "ipa_manifold": "pt:IPA manifold",
}
FLOWS = {"lox": "mdot:lox_tank_exit", "ipa": "mdot:ipa_tank_exit"}


def _spec(m, setpoint_psig, bottle_l, bottle_psig, lox_fill, ipa_fill, calibration):
    spec = replace(cm.design_spec(m), regulator_setpoint=cm.psig(setpoint_psig), bottle_volume=bottle_l * 1e-3,
                   bottle_pressure=cm.psig(bottle_psig), lox_fill=lox_fill, ipa_fill=ipa_fill)
    if calibration is not None and calibration.lox_tank_l:
        spec = replace(spec, lox_tank_volume=calibration.lox_tank_l * 1e-3)
    return spec


def _build(m, spec, burn_s, calibration, eta_cstar, engine):
    sim = m.stand.Hotfire(m.ENGINES[engine], m.stand_cfg.HotfireTest(f"{burn_s:.2f} s burn", burn_s), spec)
    cm.apply_calibration(sim.system, calibration)
    if eta_cstar:
        sim.system.nozzle.eta_cstar = eta_cstar
    return sim


def _burn_window(t, pc_psig, threshold=100.0):
    on = np.flatnonzero(pc_psig > threshold)
    if not len(on):
        return None
    return float(t[on[0]]), float(t[on[-1]])


def run_stand(setpoint_psig, burn_s, bottle_l, bottle_psig, lox_fill, ipa_fill, calibration, eta_cstar=0.0,
              engine="Flamingo-2", tries=3):
    """The model's stand hotfire, its burn length (chamber above 100 psig) matched to burn_s.
    Returns dict(t = time from the model's chamber pressure rise [s], series in psig / kg/s / lbf, burn, eta,
    warnings, end_reason)."""
    m = cm._import_model()
    spec = _spec(m, setpoint_psig, bottle_l, bottle_psig, lox_fill, ipa_fill, calibration)
    ideal = burn_s
    r = sim = win = None
    for _ in range(tries):
        sim = _build(m, spec, ideal, calibration, eta_cstar, engine)
        r = sim.run(dt_out=0.01)
        win = _burn_window(r.t, cm.to_psig(r["p:chamber"]))
        if win is None:
            raise RuntimeError("the model's chamber pressure never rose above 100 psig")
        if abs((win[1] - win[0]) - burn_s) < 0.05:
            break
        ideal += burn_s - (win[1] - win[0])
    assert r is not None and sim is not None and win is not None
    out = {"t": r.t - win[0], "burn": win[1] - win[0], "eta": sim.system.nozzle.eta_cstar,
           "warnings": list(r.warnings), "end_reason": r.end_reason,
           "prepress_bottle": float(cm.to_psig(spec.prepress_bottle_pressure(None)))}
    for key in set(CHANNELS.values()) | {"p:reg_out", "p:copv"}:
        if key in r.data:
            out[key] = cm.to_psig(r[key])
    for key in FLOWS.values():
        out[key] = np.asarray(r[key], dtype=float)
    out["thrust"] = np.asarray(r["thrust"], dtype=float) / LBF
    return out


def means(run, skip_start, skip_end):
    """Burn means of a run_stand result over the same window the analysis averages the data over"""
    t = run["t"]
    w = (t >= skip_start) & (t <= run["burn"] - skip_end)
    if np.count_nonzero(w) < 2:
        w = (t >= 0) & (t <= run["burn"])
    return {k: float(np.mean(v[w])) for k, v in run.items() if isinstance(v, np.ndarray) and k != "t" and len(v) == len(t)}


def feed_from_tanks(lox_tank_psig, calibration, ipa_tank_psig=None, ipa_venturi_inlet_psig=None, eta_cstar=0.0,
                    engine="Flamingo-2"):
    """The liquid network solved at these tank pressures [psig], in burn. Without an IPA tank pressure, the IPA
    ullage is found so the model's IPA venturi inlet matches the measured one, or else taken equal to the LOX tank.
    Returns dict of psig / kg/s / lbf, and the IPA tank pressure used."""
    m = cm._import_model()
    spec = cm.design_spec(m)
    if calibration is not None and calibration.lox_tank_l:
        spec = replace(spec, lox_tank_volume=calibration.lox_tank_l * 1e-3)
    sim = _build(m, spec, 3.0, calibration, eta_cstar, engine)
    sim.set_phase("burn")

    def solve(p_lox, p_ipa):
        y = sim.initial_state()
        for i, (p, pu) in enumerate((("lox", p_lox), ("ipa", p_ipa))):
            m_l = 0.8 * y[2 + 3 * i]        # mid-burn liquid load; the solve hardly depends on it
            v_u = sim.system.tank(p).volume - m_l / sim.system.liquid(p).rho
            y[2 + 3 * i], y[3 + 3 * i] = m_l, cm.psig(pu) * v_u / (sim.gas.R * y[4 + 3 * i])
        sim.x = None
        sol, _ = sim.solve_network(y)
        out = {"p:chamber": float(cm.to_psig(sol.pressure("chamber"))),
               "thrust": float(sol.element_state("nozzle")["thrust"]) / LBF, "p:lox_ullage": p_lox, "p:ipa_ullage": p_ipa}
        for p in ("lox", "ipa"):
            mdot, liq = sol.flow(f"{p}_tank_exit"), sim.system.liquid(p)
            v = sim.net.element(f"{p}_venturi")
            static = sol.pressure(f"{p}_venturi_in") - mdot ** 2 / (2 * liq.rho * (np.pi / 4 * v.inlet_d ** 2) ** 2)
            out[FLOWS[p]] = float(mdot)
            out[f"pt:{p.upper()} venturi inlet"] = float(cm.to_psig(static))
            out[f"pt:{p.upper()} manifold"] = float(cm.to_psig(sol.pressure(f"{p}_manifold")))
        return out

    if ipa_tank_psig is not None:
        return solve(lox_tank_psig, ipa_tank_psig)
    p_ipa = lox_tank_psig
    out = solve(lox_tank_psig, p_ipa)
    if ipa_venturi_inlet_psig is not None:
        for _ in range(10):
            err = out["pt:IPA venturi inlet"] - ipa_venturi_inlet_psig
            if abs(err) < 0.2:
                break
            p_ipa -= err
            out = solve(lox_tank_psig, p_ipa)
    return out
