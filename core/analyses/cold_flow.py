"""Cold flow (water through the feed system, nozzle off): measured flows, injector CdA and feed-line losses
of each flow, and the system model's prediction of the same test (core/coldflow_model.py) on top of the data.

The valve timeline for the model comes from the data:
  press open    a tank (LOX tank top, IPA venturi inlet) rising through `press_psi` with its main valve shut
  main open     the manifold pressure above `manifold_psi`, widened to where the venturi dP is above `dp_psi`
  press closed  both press valves, before a blowdown (a flow longer than `blowdown_s`) or a flow after which no
                tank climbs back; open again where a tank rises for good
  vent          the run stops where a tank falls back through `press_psi` with its main valve shut
It can be typed in instead (events separated by ';': '<time> open|close LOX|IPA press|main').

A file can hold several tests (a folder of per-test exports, combined): the per-test "Test Time" starting again
marks the next test, and the test is picked like the fills of the COPV fill analysis.
"""

import re
from dataclasses import replace
from datetime import datetime
from typing import Any

import numpy as np

from core import log_reader
from core.analyses.base import Analysis, AnalysisError, Export, Param, Plot, Result, Series, Test, number
from core.dataset import find_channel

PSI = 6894.757293168
M_PER_IN = 0.0254
LBF = 4.4482216152605
LEGS = ("LOX", "IPA")
CALIBRATIONS = ["Calibrated (10-24-26 cold flows)", "Model as it is", "Both"]

# From the 10-24-26 cold flows (tools/fit_cold_flow.py): the model's own elements, with these added
# Fitted to the 10-24-26 water flows of Tests 8-11 (see README, "Cold flow calibration"): injector Cd multipliers,
# added K (on the 0.442 in tube) upstream and downstream of the venturi inlet PT, the regulator droop in psi per L/s
# of nitrogen, and the LOX tank volume the run-outs of the two blowdowns call for
CALIBRATED: dict[str, Any] = dict(lox_injector_cd=1.066, ipa_injector_cd=1.136, lox_k_up=2.20, ipa_k_up=2.01, lox_k_down=4.11,
                  ipa_k_down=2.64, regulator_droop=73.5, regulator_droop_form="volume", lox_tank_l=30.5)


def test_segments(test_time, min_rows=50):
    """Row ranges [(a, b)) of the tests in a file: the per-test Test Time dropping by more than a second (starting
    again) marks the next test"""
    cuts = np.where(np.diff(test_time) < -1.0)[0] + 1
    edges = [0, *cuts.tolist(), len(test_time)]
    return [(a, b) for a, b in zip(edges, edges[1:]) if b - a >= min_rows]


NAME_CLOCK = re.compile(r"(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})")


def _test_names(path):
    """{clock time (unix) in the name: name before it} of the files a combined log was made from. The stand app
    names a test's export by the clock at its Test Time 0, like Test03_2026-10-24_17-02-54_DAQ_T7_Pro.csv."""
    try:
        sources = log_reader.open_file(path).combined_from or [path.name]
    except OSError:
        return {}
    names = {}
    for name in sources:
        m = NAME_CLOCK.search(name)
        if m:
            try:
                when = datetime.strptime(f"{m[1]} {m[2]}:{m[3]}:{m[4]}", "%Y-%m-%d %H:%M:%S").timestamp()
            except ValueError:
                continue
            names[when] = name[:m.start()].rstrip("_- ") or name
    return names


def parse_test_numbers(text):
    """{test numbers} from '7-11' or 'Test07, Test09, 10'. Empty: None (every test)."""
    if not str(text).strip():
        return None
    out = set()
    for part in str(text).replace(";", ",").split(","):
        m = re.fullmatch(r"\s*\D*?(\d+)\s*(?:-\s*\D*?(\d+))?\s*", part)
        if not m:
            raise AnalysisError(f"can't read '{part.strip()}' in the water tests: write numbers or names like 7-11 or Test07, Test08")
        a = int(m[1])
        out.update(range(a, int(m[2] or a) + 1))
    return out


def venturi_flow(dp_psi, throat_in, inlet_in, cd, rho):
    area = np.pi / 4 * (throat_in * M_PER_IN) ** 2
    beta4 = (throat_in / inlet_in) ** 4
    with np.errstate(invalid="ignore"):
        return cd * area * np.sqrt(2 * rho * np.clip(dp_psi, 0, None) * PSI / (1 - beta4))


def ambient_offset(v, low_band=5.0):
    """Zero offset of a gauge channel: the median of its lowest readings (vented / before pressurizing)"""
    v = v[np.isfinite(v)]
    if not len(v):
        return 0.0
    floor = np.percentile(v, 1)
    return float(np.median(v[v <= floor + low_band]))


def runs(mask):
    """[(first, end)] index ranges where mask is True (end not included)"""
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    return list(zip(edges[::2], edges[1::2]))


def _reopen(t, x, busy, after, before, reopen_psi, window=10.0):
    """When a press valve opened again, from one tank's pressure x between after and before: the first rise of
    more than reopen_psi (or 5 % of the pressure) in `window` s, which the ullage gas warming back up after a flow
    with the press shut (a few psi, levelling off) doesn't give. None if it doesn't rise. busy: that leg's flows."""
    ts = np.arange(after, before - window, 0.25)
    if not len(ts):
        return None
    ok = np.ones(len(ts), bool)
    for a, b in busy:   # windows that touch one of its flows (the venturi inlet jumps when the main shuts)
        ok &= (ts + window < a - 0.5) | (ts > b + 1.5)
    p0, p1 = np.interp(ts, t, x), np.interp(ts + window, t, x)
    rising = ok & (p1 - p0 > np.maximum(reopen_psi, 0.05 * np.abs(p0)))
    if not rising.any():
        return None
    t0 = float(ts[np.argmax(rising)])
    tt = np.arange(t0, t0 + window, 0.25)
    slope = np.interp(tt + 1.0, t, x) - np.interp(tt, t, x)     # psi per s, over the next second
    return float(tt[np.argmax(slope >= 0.5 * slope.max())])


def detect_timeline(t, tank, manifold, press_psi=10.0, manifold_psi=5.0, blowdown_s=6.0, min_samples=2, min_flow_s=0.3,
                    after_last_flow=20.0, no_flow_span=60.0, dp=None, dp_psi=3.0, max_extend=3.0, recovery_ratio=0.09,
                    reopen_psi=8.0):
    """(events, flows, t_start, t_end) from zeroed pressures by leg. events: [(t, action, valve)] in test time,
    flows: [(leg, t_open, t_close)]. The run starts at the pressurization the first flow belongs to and ends at the
    first vent, or `after_last_flow` s after the last flow.

    A flow is the manifold above manifold_psi, widened (up to max_extend s each way) to where the venturi dP is above
    dp_psi: at low tank pressures the manifold hardly rises, but the venturi still sees the water.

    The LOX and IPA press valves are taken to move together (as on the stand). They are open from the first
    pressurization. A flow group shuts them (just before it) if it is a blowdown (longer than blowdown_s) or if no
    tank it drew from recovers after its main shuts: with the press open a tank climbs back by more than
    recovery_ratio of its drop within 5 s. They open again where a tank rises for good (see _reopen)."""
    n = len(t)
    half = lambda i: float(0.5 * (t[max(i - 1, 0)] + t[min(i, n - 1)]))
    flows = []
    for leg in LEGS:
        wide = runs(dp[leg] > dp_psi) if dp is not None else []
        spans = []
        for a, b in runs(manifold[leg] > manifold_psi):
            if b - a < min_samples:
                continue
            lo, hi = a, b
            for c, d in wide:
                if c < b and d > a:
                    lo = min(lo, max(c, int(np.searchsorted(t, t[a] - max_extend))))
                    hi = max(hi, min(d, int(np.searchsorted(t, t[min(b, n - 1)] + max_extend))))
            if spans and lo <= spans[-1][1]:
                spans[-1] = (spans[-1][0], max(spans[-1][1], hi))
            else:
                spans.append((lo, hi))
        flows += [(leg, half(a), half(b)) for a, b in spans if half(b) - half(a) >= min_flow_s]
    flows.sort(key=lambda f: f[1])
    shut = {leg: np.ones(n, bool) for leg in LEGS}      # main valve shut (and settled for a second)
    for leg, t0, t1 in flows:
        shut[leg] &= ~((t >= t0 - 0.2) & (t <= t1 + 1.0))
    ups, downs = {}, {}
    for leg in LEGS:
        r = runs(tank[leg] > press_psi)
        ups[leg] = [half(a) for a, b in r if a > 0 and shut[leg][a]]
        downs[leg] = [half(b) for a, b in r if b < n and shut[leg][b]]
    if flows:
        anchor = flows[0][1]
    else:
        last = [u for leg in LEGS for u in ups[leg]]
        if not last:
            return [], [], float(t[0]), float(t[-1])
        anchor = max(last) + 1e-6
    vents_before = [d for leg in LEGS for d in downs[leg] if d < anchor]
    after = max(vents_before) if vents_before else -np.inf
    starts = {leg: max([u for u in ups[leg] if after < u <= anchor], default=None) for leg in LEGS}
    t_start = min([u for u in starts.values() if u is not None], default=anchor) - 0.5
    t_start = max(t_start, float(t[0]))
    vents = [d for leg in LEGS for d in downs[leg] if d > t_start + 1.0 and (not flows or d > flows[-1][2])]
    t_end = min(vents + [float(t[-1]), (flows[-1][2] + after_last_flow) if flows else t_start + no_flow_span])
    events = []
    for leg in LEGS:
        i0 = min(int(np.searchsorted(t, t_start)), n - 1)
        if starts[leg] is not None:
            events.append((starts[leg], "open", f"{leg} press"))
        elif tank[leg][i0] > press_psi:        # pressurized before the run starts
            events.append((t_start, "open", f"{leg} press"))
    flows = [f for f in flows if f[1] < t_end]
    groups = []      # flows that overlap (within a second)
    for f in flows:
        if groups and f[1] <= max(g[2] for g in groups[-1]) + 1.0:
            groups[-1].append(f)
        else:
            groups.append([f])
    at = lambda x, s: float(np.interp(s, t, x))
    busy = {leg: [(a, b) for l, a, b in flows if l == leg] for leg in LEGS}
    press_open = True
    for i, group in enumerate(groups):
        g0, g1 = min(f[1] for f in group), max(f[2] for f in group)
        following = groups[i + 1][0][1] if i + 1 < len(groups) else t_end
        if press_open:
            closed = any(b - a > blowdown_s for _, a, b in group)
            if not closed:
                ratios = []
                for leg, a, b in group:
                    drop = at(tank[leg], a - 1.0) - at(tank[leg], b - 0.1)
                    end = min(b + 5.0, following - 0.2)
                    if drop > 5.0 and end > b + 1.5:
                        ratios.append((at(tank[leg], end) - at(tank[leg], b + 0.6)) / drop)
                closed = bool(ratios) and max(ratios) < recovery_ratio
            if closed:
                events += [(g0 - 1e-3, "close", "LOX press"), (g0 - 1e-3, "close", "IPA press")]
                press_open = False
        events += [e for leg, a, b in group for e in ((a, "open", f"{leg} main"), (min(b, t_end), "close", f"{leg} main"))]
        if not press_open:
            found = [r for leg in LEGS if (r := _reopen(t, tank[leg], busy[leg], g1 + 1.5, following, reopen_psi)) is not None]
            if found:
                events += [(min(found), "open", "LOX press"), (min(found), "open", "IPA press")]
                press_open = True
    events.sort(key=lambda e: e[0])
    return events, flows, t_start, t_end


EVENT_LINE = re.compile(r"^\s*([-+]?\d*\.?\d+)\s+(open|close)\s+(lox|ipa)\s+(press|main)\s*$", re.I)


def format_timeline(events):
    return "; ".join(f"{t:.2f} {a} {v}" for t, a, v in events)


def parse_timeline(text):
    events = []
    for line in str(text).replace(";", "\n").splitlines():
        if not line.strip() or line.strip().startswith("#"):
            continue
        m = EVENT_LINE.match(line)
        if not m:
            raise AnalysisError(f"can't read the timeline line '{line.strip()}'. Write '<time> open|close LOX|IPA press|main', with ';' between events.")
        events.append((float(m[1]), m[2].lower(), f"{m[3].upper()} {m[4].lower()}"))
    return sorted(events, key=lambda e: e[0])


class ColdFlow(Analysis):
    name = "Cold flow"
    uses_tests = True
    description = (
        "Water flows through the feed system with the nozzle off. Measures each flow (venturi mass flows, injector CdA "
        "from the manifold pressures, tank-to-venturi and venturi-to-manifold losses as K on the feed tube, jet force) and "
        "runs the WISP system model (external/system-model) through the same valve timeline, so the prediction is "
        "drawn on top of the data. The model can run as it is or with the calibration from the 10-24-26 cold flows."
    )

    def params(self, dataset):
        labels = dataset.labels
        psi = ["psi"]
        ch = lambda *kw: find_channel(labels, psi, *kw)
        return [
            Param("lox_tank", "LOX tank", ch(["lox", "tank"]), "channel", units=psi, group="Channels"),
            Param("ipa_tank", "IPA tank", ch(["ipa", "tank"]), "channel", units=psi, optional=True, group="Channels",
                  help="Empty: the IPA venturi inlet with the IPA main shut stands in for it"),
            Param("lox_inlet", "LOX venturi inlet", ch(["lox", "venturi", "inlet"]), "channel", units=psi, group="Channels"),
            Param("lox_throat", "LOX venturi throat", ch(["lox", "venturi", "throat"]), "channel", units=psi, group="Channels"),
            Param("ipa_inlet", "IPA venturi inlet", ch(["ipa", "venturi", "inlet"]), "channel", units=psi, group="Channels"),
            Param("ipa_throat", "IPA venturi throat", ch(["ipa", "venturi", "throat"]), "channel", units=psi, group="Channels"),
            Param("ipa_outlet", "IPA venturi outlet", ch(["ipa", "venturi", "outlet"]), "channel", units=psi, optional=True, group="Channels"),
            Param("lox_manifold", "LOX manifold", ch(["lox", "manifold"]), "channel", units=psi, group="Channels"),
            Param("ipa_manifold", "IPA manifold", ch(["ipa", "manifold"]), "channel", units=psi, group="Channels"),
            Param("load_cell", "Load cell", find_channel(labels, ["lbs", "lbf"], ["chamber"], ["load"], []), "channel",
                  units=["lbs", "lbf"], optional=True, group="Channels"),
            Param("test_time", "Test time", find_channel(labels, ["s"], ["test", "time"]), "channel", units=["s"], optional=True,
                  group="Channels", help="The sequence's own clock. Empty: seconds since the start of the file"),
            Param("water_rho", "Water density [kg/m^3]", 998.0, group="Flow"),
            Param("lox_cd", "LOX venturi Cd", 0.964, group="Flow"),
            Param("lox_throat_in", "LOX venturi throat [in]", 9 / 32, group="Flow"),
            Param("ipa_cd", "IPA venturi Cd", 0.989, group="Flow"),
            Param("ipa_throat_in", "IPA venturi throat [in]", 5 / 16, group="Flow"),
            Param("venturi_inlet_in", "Venturi inlet [in]", 0.5, group="Flow"),
            Param("feed_tube_in", "Feed tube ID [in]", 0.442, group="Flow", help="The velocity the K values are on"),
            Param("water_tests", "Tests that flowed water (empty = every test with a flow)", "", "text", per_file=True,
                  group="Timeline", help="For a file with several tests, like '7-11' or 'Test07, Test09'. Leak checks and "
                                         "nitrogen flows look like flows too, and the model would run them as water."),
            Param("press_psi", "Pressurized above [psi]", 10.0, group="Timeline"),
            Param("manifold_psi", "Flowing above, manifold [psi]", 5.0, group="Timeline"),
            Param("dp_psi", "Flowing above, venturi dP [psi]", 3.0, group="Timeline",
                  help="Widens each flow found from the manifold to where the venturi still sees water"),
            Param("blowdown_s", "Flows longer than this are blowdowns, press shut [s]", 6.0, group="Timeline"),
            Param("timeline", "Valve timeline (empty = from the data)", "", "text", per_file=True, group="Timeline",
                  help="Events separated by ';': '<test time> open|close LOX|IPA press|main'. The detected one is in the notes. "
                       "On a file with several tests it's used for the test that is run."),
            Param("run_model", "Run the system model", True, "bool", group="System model"),
            Param("calibration", "Model", CALIBRATIONS[0], "choice", choices=CALIBRATIONS, group="System model"),
            Param("bottle_psig", "N2 bottle at the start [psig]", 2000.0, per_file=True, group="System model",
                  help="Not logged. With the calibrated regulator droop it hardly matters while the regulator isn't wide open."),
            Param("setpoint_psig", "Regulator lock-up [psig] (0 = from the data)", 0.0, per_file=True, group="System model"),
            Param("lox_fill", "LOX tank water fill [%]", 75.0, per_file=True, group="System model",
                  help="Of the 45 L tank. Not logged: it sets how fast the tank pressure sags during a flow."),
            Param("ipa_fill", "IPA tank water fill [%]", 50.0, per_file=True, group="System model", help="Of the 14 L tank"),
            Param("engine", "Injector of", "Flamingo-2", "choice", choices=["Flamingo-2"], group="System model"),
            Param("find_setpoint", "Find the hotfire regulator setpoint (about a minute)", False, "bool", group="Hotfire setpoint",
                  help="Runs the model's stand hotfire (Flamingo-2, LOX/IPA, fresh 2265 psig bottle) with the same model choice, "
                       "and searches the setpoint that gives the target mean chamber pressure"),
            Param("target_pc", "Target mean chamber pressure [psig]", 500.0, group="Hotfire setpoint"),
            Param("burn_time", "Burn time [s]", 7.0, group="Hotfire setpoint"),
        ]

    def find_tests(self, dataset, values):
        whole = [Test(dataset.path.name, {"rows": (0, len(dataset.time))})]
        if not values["test_time"]:
            return whole
        tt = dataset.column(values["test_time"])
        segments = test_segments(tt)
        if len(segments) <= 1:
            return whole
        names = _test_names(dataset.path) if dataset.has_clock else {}
        tests = []
        for n, (a, b) in enumerate(segments):
            label = f"Test {n + 1}"
            if dataset.has_clock:
                zero = float(dataset.time[a] - tt[a])  # clock at Test Time 0
                near = [w for w in names if abs(w - zero) < 2.5]
                if near:
                    label = names[min(near, key=lambda w: abs(w - zero))]
                label += f": {datetime.fromtimestamp(zero):%H:%M:%S}"
            name = label.split(":")[0]
            digits = re.findall(r"\d+", name)
            tests.append(Test(f"{label}, Test Time {tt[a]:.0f} to {tt[b - 1]:.0f} s",
                              {"rows": (a, b), "name": name, "number": int(digits[-1]) if digits else n + 1}))
        wanted = parse_test_numbers(values["water_tests"])
        if wanted is not None:
            picked = [t for t in tests if t.info["number"] in wanted]
            if not picked:
                raise AnalysisError(f"none of the tests in this file is in '{values['water_tests']}'")
            return picked
        with_flows = [t for t in tests if self.measure(self._part(dataset, t), values)["flows"]]
        return with_flows or tests

    @staticmethod
    def _part(dataset, test):
        a, b = test.info["rows"]
        return replace(dataset, time=dataset.time[a:b], values=dataset.values[a:b])

    # ------------------------------------------------------------------ measurement
    def measure(self, dataset, values) -> dict[str, Any]:
        rho = values["water_rho"]
        t = dataset.column(values["test_time"]) if values["test_time"] else dataset.t
        raw = {k: dataset.column(values[k]) for k in ("lox_tank", "lox_inlet", "lox_throat", "ipa_inlet", "ipa_throat",
                                                      "lox_manifold", "ipa_manifold")}
        for k in ("ipa_tank", "ipa_outlet", "load_cell"):
            if values[k]:
                raw[k] = dataset.column(values[k])
        g, offsets = {}, {}
        for k, v in raw.items():
            if k == "load_cell":
                continue
            offsets[k] = ambient_offset(v)
            g[k] = v - offsets[k]
        man = {"LOX": g["lox_manifold"], "IPA": g["ipa_manifold"]}
        closed = (man["LOX"] < 3) & (man["IPA"] < 3)
        if "load_cell" in raw:
            offsets["load_cell"] = float(np.median(raw["load_cell"][closed])) if closed.sum() > 10 else 0.0
            g["load_cell"] = raw["load_cell"] - offsets["load_cell"]
        flow, dp = {}, {}
        for leg in LEGS:
            p = leg.lower()
            d = g[f"{p}_inlet"] - g[f"{p}_throat"]
            quiet = (g[f"{p}_inlet"] > 30) & closed
            offsets[f"{p}_dp"] = float(np.median(d[quiet])) if quiet.sum() >= 20 else 0.0
            dp[leg] = d - offsets[f"{p}_dp"]
            flow[leg] = venturi_flow(dp[leg], values[f"{p}_throat_in"], values["venturi_inlet_in"], values[f"{p}_cd"], rho)
            flow[leg] = np.where(dp[leg] > 0.5, flow[leg], 0.0)
        tank = {"LOX": g["lox_tank"], "IPA": g["ipa_tank"] if "ipa_tank" in g else g["ipa_inlet"]}
        events, flows, t_start, t_end = detect_timeline(t, tank, man, values["press_psi"], values["manifold_psi"], values["blowdown_s"],
                                                        dp=dp, dp_psi=values["dp_psi"])
        for leg in LEGS:     # the venturi dP noise reads as ~0.15 kg/s when nothing flows
            on = np.zeros(len(t), bool)
            for l, a, b in flows:
                if l == leg:
                    on |= (t >= a) & (t <= b)
            flow[leg] = np.where(on, flow[leg], 0.0)
        return dict(t=t, g=g, offsets=offsets, flow=flow, dp=dp, tank=tank, man=man, events=events, flows=flows,
                    t_start=t_start, t_end=t_end, rho=rho)

    def flow_table(self, m, values):
        """One row per flow: means over the steady part, 0.5 s after opening to 0.5 s before closing (the valves take
        about 0.4 s to shut). A flow is a blowdown if it, or a flow it overlaps, is longer than blowdown_s."""
        t, g, rho = m["t"], m["g"], m["rho"]
        a_tube = np.pi / 4 * (values["feed_tube_in"] * M_PER_IN) ** 2
        rows = []
        flows = m["flows"]
        long_ = [(a, b) for _, a, b in flows if b - a > values["blowdown_s"]]
        for leg, t0, t1 in flows:
            p = leg.lower()
            w = (t >= t0 + 0.5) & (t <= t1 - 0.5)
            if w.sum() < 3:
                w = (t >= t0) & (t <= t1)
            if not w.any():
                continue
            mdot = float(np.mean(m["flow"][leg][w]))
            q = mdot ** 2 / (2 * rho * a_tube ** 2) / PSI      # feed tube dynamic pressure [psi]
            manifold = float(np.mean(m["man"][leg][w]))
            inlet = float(np.mean(g[f"{p}_inlet"][w]))
            k_up = np.nan
            if leg == "LOX" or "ipa_tank" in g:
                tank = g["lox_tank" if leg == "LOX" else "ipa_tank"][w]
                k_up = float(np.mean(tank - g[f"{p}_inlet"][w])) / q if q > 0 else np.nan
            else:   # no IPA tank PT: the venturi inlet reads the tank pressure just after the IPA main shuts
                after = np.flatnonzero(t > t1 + 0.05)
                before = np.flatnonzero((t < t1 - 0.05) & (t > t0))
                if len(after) and len(before):
                    q_end = m["flow"][leg][before[-1]] ** 2 / (2 * rho * a_tube ** 2) / PSI
                    k_up = float(g["ipa_inlet"][after[0]] - g["ipa_inlet"][before[-1]]) / q_end if q_end > 0 else np.nan
            cda = mdot / np.sqrt(2 * rho * manifold * PSI) if manifold > 0 else np.nan
            v_jet = np.sqrt(2 * max(manifold, 0) * PSI / rho)
            rows.append(dict(leg=leg, t0=t0, t1=t1, mdot=mdot, manifold=manifold, inlet=inlet, cda=cda, k_up=k_up,
                             k_down=(inlet - manifold) / q if q > 0 else np.nan, jet=mdot * v_jet / LBF,
                             load_cell=float(np.mean(g["load_cell"][w])) if "load_cell" in g else np.nan,
                             blowdown=any(a - 1.0 <= t1 and t0 <= b + 1.0 for a, b in long_)))
        return rows

    # ------------------------------------------------------------------ model
    def model_setup(self, m, values, events, calibration):
        from core import coldflow_model as cm
        t, tank = m["t"], m["tank"]
        setpoint = values["setpoint_psig"]
        if setpoint <= 0:
            if m["flows"]:
                t0 = m["flows"][0][1]
                w = (t > t0 - 1.5) & (t < t0 - 0.2)
                setpoint = float(max(np.mean(tank["LOX"][w]) if w.any() else 0, np.mean(tank["IPA"][w]) if w.any() else 0))
            else:
                w = (t > m["t_start"]) & (t < m["t_end"])
                setpoint = float(max(np.percentile(tank["LOX"][w], 95), np.percentile(tank["IPA"][w], 95))) if w.any() else 0.0
        if setpoint < 5:
            raise AnalysisError("couldn't find the regulator lock-up pressure in the data; type it in")
        i0 = int(np.searchsorted(t, m["t_start"]))
        i0 = min(max(i0, 0), len(t) - 1)
        return cm.ColdFlowSetup(events=events, t_start=m["t_start"], t_end=m["t_end"], setpoint_psig=setpoint,
                                bottle_psig=values["bottle_psig"], lox_fill=values["lox_fill"] / 100,
                                ipa_fill=values["ipa_fill"] / 100, lox_tank_psig=max(float(tank["LOX"][i0]), 0.0),
                                ipa_tank_psig=max(float(tank["IPA"][i0]), 0.0), engine=values["engine"],
                                calibration=calibration)

    # ------------------------------------------------------------------ run
    def run(self, dataset, values, test_index=0):
        tests = self.tests_for(dataset, values)
        test = tests[min(test_index, len(tests) - 1)]
        stem = dataset.path.stem
        if "name" in test.info:
            stem = f"{stem}_{test.info['name']}"
            dataset = self._part(dataset, test)
        m: dict[str, Any] = self.measure(dataset, values)
        t, g = m["t"], m["g"]
        notes = []
        detected = format_timeline(m["events"])
        events = parse_timeline(values["timeline"]) if values["timeline"].strip() else m["events"]
        if values["timeline"].strip():
            t_start = min(e[0] for e in events) - 0.5 if events else m["t_start"]
            m = dict(m, t_start=t_start, t_end=max(m["t_end"], max(e[0] for e in events) + 5.0) if events else m["t_end"])
            m["t_end"] = min(m["t_end"], float(t[-1]))
        notes.append("Valve timeline found in the data (copy it into 'Valve timeline' to change it): " + (detected or "(none)"))
        rows = self.flow_table(m, values)

        predictions = []
        if values["run_model"] and events:
            from core import coldflow_model as cm
            wanted = {"Calibrated (10-24-26 cold flows)": ["calibrated"], "Model as it is": ["nominal"],
                      "Both": ["nominal", "calibrated"]}[values["calibration"]]
            for which in wanted:
                cal = cm.Calibration(**CALIBRATED) if which == "calibrated" else cm.Calibration()
                try:
                    setup = self.model_setup(m, values, events, cal)
                    pred = cm.predict(setup)
                except cm.ModelUnavailable as e:
                    notes.append(f"System model not run: {e}")
                    break
                except Exception as e:      # noqa: BLE001 - a model failure shouldn't hide the measurements
                    notes.append(f"System model ({which}) failed: {e}")
                    continue
                predictions.append((which, setup, pred))
            if predictions:
                s = predictions[0][1]
                notes.append(f"System model {cm.model_version()}: regulator lock-up {s.setpoint_psig:.0f} psig, bottle "
                             f"{s.bottle_psig:.0f} psig, LOX fill {s.lox_fill * 100:.0f} %, IPA fill {s.ipa_fill * 100:.0f} %, "
                             f"run {s.t_start:.1f} to {s.t_end:.1f} s. " + predictions[-1][2].end_reason + ".")
        elif values["run_model"]:
            notes.append("No valve events in the data, so the model wasn't run.")

        summary = [("Test", test.label)] if "name" in test.info else []
        summary.append(("Flows found", str(len(rows))))
        zero_text = ", ".join(f"{k.replace('_', ' ')} {v:+.2f}" for k, v in m["offsets"].items())
        summary.append(("Zero offsets taken out [psi, lbs]", zero_text))
        table = [["Flow", "Open [s]", "Shut [s]", "Flow [kg/s]", "Manifold [psig]", "Injector CdA [mm^2]",
                  "Tank -> venturi K", "Venturi -> manifold K", "Jet force [lbf]", "Load cell, both legs [lbf]"]]
        for n, r in enumerate(rows):
            table.append([f"{r['leg']}{' (blowdown)' if r['blowdown'] else ''}", f"{r['t0']:.2f}", f"{r['t1']:.2f}", number(r["mdot"]),
                          number(r["manifold"]), number(r["cda"] * 1e6), number(r["k_up"], 3), number(r["k_down"], 3),
                          number(r["jet"], 3), number(r["load_cell"], 3)])
        steady = [r for r in rows if not r["blowdown"] and r["mdot"] > 0.9 and r["manifold"] > 20]
        for leg in LEGS:
            mine = [r for r in steady if r["leg"] == leg]
            if mine:
                w = np.array([r["mdot"] ** 2 for r in mine])
                avg = lambda k: float(np.average([r[k] for r in mine], weights=w)) if all(np.isfinite(r[k]) for r in mine) else np.nan
                summary.append((f"{leg} injector CdA (flows over 0.9 kg/s)", f"{avg('cda') * 1e6:.2f} mm^2"))
                summary.append((f"{leg} K tank -> venturi inlet / venturi inlet -> manifold", f"{avg('k_up'):.2f} / {avg('k_down'):.2f}"))

        # model vs data at the flows
        for which, setup, pred in predictions:
            for r in steady:
                pw = (pred.t >= r["t0"] + 0.5) & (pred.t <= r["t1"] - 0.5)
                if not pw.any():
                    continue
                leg = r["leg"]
                summary.append((f"{which.title()} model, {leg} flow at {r['t0']:.1f} s: flow / manifold",
                                f"{np.mean(pred.channels[f'{leg} flow'][pw]):.3f} kg/s ({np.mean(pred.channels[f'{leg} flow'][pw]) / r['mdot'] - 1:+.1%}) / "
                                f"{np.mean(pred.channels[f'{leg} manifold'][pw]):.0f} psig (measured {r['manifold']:.0f})"))

        plots = self.make_plots(m, rows, predictions, values)
        if values["find_setpoint"]:
            self.hotfire_setpoints(values, summary, plots, notes)
        exports = [Export("Export data and model CSV", f"{stem}_cold_flow.csv", ".csv",
                          lambda path: write_csv(path, m, predictions))]
        return Result(summary=summary, plots=plots, notes=notes, exports=exports, table=table)

    def make_plots(self, m, rows, predictions, values):
        t, g = m["t"], m["g"]
        shown = (t >= m["t_start"] - 5) & (t <= m["t_end"] + 5) if m["events"] else np.ones(len(t), bool)
        ts = t[shown]
        dash = {"nominal": "dotted", "calibrated": "dashed"}
        colors = {"LOX tank": (60, 140, 230), "IPA tank": (230, 120, 40), "LOX venturi inlet": (40, 90, 170),
                  "IPA venturi inlet": (200, 80, 30), "LOX manifold": (120, 190, 250), "IPA manifold": (250, 180, 90),
                  "LOX flow": (60, 140, 230), "IPA flow": (230, 120, 40), "Jet force": (40, 40, 40)}

        def model_series(names):
            out = []
            for which, _, pred in predictions:
                for name in names:
                    out.append(Series(f"{name}, model ({which})", pred.t, pred.channels[name], style=dash[which],
                                      color=colors.get(name)))
            return out

        flow_lines = [Series("flows", np.array([x for r in rows for x in (r["t0"], r["t1"])]), style="vline", color=(160, 160, 160))] if rows else []
        tanks = [Series("LOX tank", ts, g["lox_tank"][shown], color=colors["LOX tank"])]
        if "ipa_tank" in g:
            tanks.append(Series("IPA tank", ts, g["ipa_tank"][shown], color=colors["IPA tank"]))
        tanks += [Series("LOX venturi inlet", ts, g["lox_inlet"][shown], color=colors["LOX venturi inlet"]),
                  Series("IPA venturi inlet", ts, g["ipa_inlet"][shown], color=colors["IPA venturi inlet"])]
        tank_names = ["LOX tank", "IPA tank", "LOX venturi inlet", "IPA venturi inlet"]
        mans = [Series("LOX manifold", ts, g["lox_manifold"][shown], color=colors["LOX manifold"]),
                Series("IPA manifold", ts, g["ipa_manifold"][shown], color=colors["IPA manifold"])]
        flows = [Series("LOX flow", ts, m["flow"]["LOX"][shown], color=colors["LOX flow"]),
                 Series("IPA flow", ts, m["flow"]["IPA"][shown], color=colors["IPA flow"])]
        plots = [
            Plot("Tank and Venturi Inlet Pressures", "Test time [s]", "Pressure [psig]", tanks + model_series(tank_names) + flow_lines, height=430),
            Plot("Manifold Pressures", "Test time [s]", "Pressure [psig]", mans + model_series(["LOX manifold", "IPA manifold"]) + flow_lines),
            Plot("Mass Flow (venturis, water)", "Test time [s]", "Mass flow [kg/s]", flows + model_series(["LOX flow", "IPA flow"]) + flow_lines),
        ]
        if "load_cell" in g:
            plots.append(Plot("Load Cell and Jet Force", "Test time [s]", "Force [lbf]",
                              [Series("Load cell (zeroed)", ts, g["load_cell"][shown], color=(120, 120, 120))]
                              + model_series(["Jet force"]) + flow_lines))
        if predictions:
            plots.append(Plot("Model: Bottle and Regulator", "Test time [s]", "Pressure [psig]",
                              model_series(["Regulator outlet"]) + [Series(f"Bottle, model ({w})", p.t, p.channels["Bottle"],
                                                                           style=dash[w], right_axis=True) for w, _, p in predictions],
                              y2label="Bottle [psig]"))
        return plots


    def hotfire_setpoints(self, values, summary, plots, notes):
        from core import coldflow_model as cm
        wanted = {"Calibrated (10-24-26 cold flows)": ["calibrated"], "Model as it is": ["nominal"],
                  "Both": ["nominal", "calibrated"]}[values["calibration"]]
        target, burn = values["target_pc"], values["burn_time"]
        series = []
        colors = {"nominal": (150, 150, 150), "calibrated": (230, 80, 60)}
        for which in wanted:
            cal = cm.Calibration(**CALIBRATED) if which == "calibrated" else cm.Calibration()
            try:
                sp, r, s, tried = cm.hotfire_setpoint(target, cal, burn)
            except cm.ModelUnavailable as e:
                notes.append(f"Hotfire setpoint not found: {e}")
                return
            except Exception as e:      # noqa: BLE001
                notes.append(f"Hotfire setpoint ({which}) failed: {e}")
                continue
            P = lambda k: float(cm.to_psig(s[k]))
            relief = float(cm.to_psig(r.cfg.ops.downstream_relief))
            summary.append((f"Hotfire, {which} model: regulator setpoint for {target:g} psig mean Pc ({burn:g} s burn)",
                            f"{sp:.0f} psig" + (f"  (above the {relief:.0f} psig relief valves)" if sp >= relief else "")))
            summary.append((f"  Pc start / mean / end, tanks LOX / IPA",
                            f"{P('pc_start'):.0f} / {P('pc_mean'):.0f} / {P('pc_end'):.0f} psig, {P('lox_tank'):.0f} / {P('ipa_tank'):.0f} psig"))
            summary.append((f"  Flows LOX / IPA, O/F, thrust",
                            f"{s['mdot_lox']:.3f} / {s['mdot_ipa']:.3f} kg/s, {s['of']:.2f}, {s['f_mean'] / LBF:.0f} lbf"))
            for w in r.warnings:
                notes.append(f"Hotfire at {sp:.0f} psig, {which} model: {w}")
            notes.append(f"Hotfire setpoint search, {which} model (setpoint -> mean Pc, psig): "
                         + ", ".join(f"{a:.0f} -> {b:.0f}" for a, b in tried))
            d, t = r.data, r.t
            style = "line" if which == "calibrated" else "dashed"
            series += [Series(f"Chamber, {which}", t, cm.to_psig(d["p:chamber"]), style=style, color=colors[which]),
                       Series(f"LOX tank, {which}", t, cm.to_psig(d["p:lox_ullage"]), style=style, color=(60, 140, 230)),
                       Series(f"IPA tank, {which}", t, cm.to_psig(d["p:ipa_ullage"]), style=style, color=(230, 120, 40)),
                       Series(f"Regulator outlet, {which}", t, cm.to_psig(d["p:reg_out"]), style=style, color=(120, 200, 120))]
        if series:
            plots.append(Plot(f"Hotfire Prediction at the Setpoint (Flamingo-2, {burn:g} s, t = 0 at LOX main open)",
                              "Time [s]", "Pressure [psig]", series, height=430))


def write_csv(path, m, predictions):
    t, g = m["t"], m["g"]
    cols = {"Test Time [s]": t}
    for k, v in g.items():
        cols[f"{k.replace('_', ' ')} (zeroed) [{'lbs' if k == 'load_cell' else 'psig'}]"] = v
    for leg in LEGS:
        cols[f"{leg} flow [kg/s]"] = m["flow"][leg]
    for which, _, pred in predictions:
        for name, v in pred.channels.items():
            unit = "kg/s" if "flow" in name else "kg" if "water" in name else "lbf" if "force" in name.lower() else "psig"
            cols[f"Model ({which}) {name} [{unit}]"] = np.interp(t, pred.t, v, left=np.nan, right=np.nan)
    header = ",".join(cols)
    data = np.column_stack(list(cols.values()))
    np.savetxt(path, data, delimiter=",", header=header, comments="", fmt="%.6g")
