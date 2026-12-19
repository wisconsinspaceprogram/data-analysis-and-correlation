"""The analyses the Analysis tab offers, in the order they are listed"""

from core.analyses.battery import BatteryDepletion
from core.analyses.cold_flow import ColdFlow
from core.analyses.copv_fill import CopvFill
from core.analyses.engine_thermal import EngineThermal
from core.analyses.hotfire import Hotfire
from core.analyses.lox_boiloff import LoxBoiloff
from core.analyses.venturi import Venturi

ANALYSES = [Hotfire(), ColdFlow(), EngineThermal(), CopvFill(), LoxBoiloff(), Venturi(), BatteryDepletion()]
BY_NAME = {a.name: a for a in ANALYSES}
