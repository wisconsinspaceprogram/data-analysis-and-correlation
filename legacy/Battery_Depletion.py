import re
from pathlib import Path
from datetime import datetime

import matplotlib.pyplot as plt


BATTERY_MESSAGE_PATTERN = re.compile(
	r"^(?P<time>\d{1,2}:\d{1,2}:\d{1,2}\.\d+)\s*,\s*\{+\s*3\s*,\s*(?P<voltage>-?\d+(?:\.\d+)?)"
)


def parse_battery_voltage(csv_path: Path):
	"""Extract elapsed time (s) and battery voltage (V) from type-3 messages."""
	records = []
	start_dt = None

	with csv_path.open("r", encoding="utf-8", errors="ignore") as file:
		for raw_line in file:
			line = raw_line.strip()
			match = BATTERY_MESSAGE_PATTERN.search(line)
			if not match:
				continue

			time_str = match.group("time")
			voltage = float(match.group("voltage"))
			timestamp = datetime.strptime(time_str, "%H:%M:%S.%f")

			if start_dt is None:
				start_dt = timestamp

			elapsed_s = (timestamp - start_dt).total_seconds()
			records.append((elapsed_s, voltage))

	return records


def main():
	script_dir = Path(__file__).resolve().parent
	csv_path = script_dir / "2026-04-23_10-12-25_ECU_RX.csv"

	if not csv_path.exists():
		raise FileNotFoundError(f"CSV not found: {csv_path}")

	records = parse_battery_voltage(csv_path)
	if not records:
		raise ValueError("No battery voltage records found with message type 3.")

	elapsed_s = [r[0] for r in records]
	voltage_v = [r[1] for r in records]

	print(f"Parsed {len(records)} battery samples from {csv_path.name}")
	print(f"Start voltage: {voltage_v[0]:.3f} V")
	print(f"End voltage:   {voltage_v[-1]:.3f} V")

	plt.figure(figsize=(10, 5))
	plt.plot(elapsed_s, voltage_v, linewidth=1.3)
	plt.xlabel("Elapsed Time (s)")
	plt.ylabel("Battery Voltage (V)")
	plt.title("Battery Voltage vs Elapsed Time")
	plt.grid(True, alpha=0.3)
	plt.tight_layout()
	plt.show()


if __name__ == "__main__":
	main()

