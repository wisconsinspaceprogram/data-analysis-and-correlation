import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
import csv
import rocketpy

## Hotfire Data Analysis
## Author: Andrew Rivedal
## Date: 02/23/2026

def combine_csvs(folder_path, output_path):
    all_files = sorted([os.path.join(folder_path, f) 
                        for f in os.listdir(folder_path) 
                        if f.endswith('.csv')])

    combined_df = pd.DataFrame()
    last_time = 0

    for file in all_files:
        try:
            with open(file, 'r') as f:
                lines = f.readlines()
                header_index = next(i for i, line in enumerate(lines) if 'Time (s)' in line)

            df = pd.read_csv(file, skiprows=header_index, on_bad_lines='skip')
            df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
            df = df.dropna()
            df.columns = [col.lower().strip() for col in df.columns]

            # Time alignment
            if len(df) > 1:
                if np.abs(df['time (s)'].iloc[0] - last_time) > 1:
                    df['time (s)'] += (last_time - df['time (s)'].iloc[0])

                timestep = df['time (s)'].iloc[1] - df['time (s)'].iloc[0]
                last_time = df['time (s)'].iloc[-1] + timestep

            combined_df = pd.concat([combined_df, df], ignore_index=True)

        except Exception:
            continue

    combined_df.to_csv(output_path, index=False)


# Combine Hotfire Data
base_path = r'C:\Users\andre\Downloads\Test Data Analysis\Hotfire Analysis\11-23-25'
test_output = os.path.join(base_path, 'Combined Hotfire Data.csv')
combine_csvs(base_path, test_output)

def process_csv(filename):
    example_file = open(filename, encoding="utf-8")
    example_reader = csv.reader(example_file)
    example_data = list(example_reader)
    example_file.close()
    return example_data


# Hotfire data
test_all = process_csv(test_output)
test_headers = test_all[0]
test_data = test_all[1:]
test_time = [float(row[0]) for row in test_data]
test_thrust = [float(row[1]) for row in test_data]
test_chamber = [float(row[2]) for row in test_data]
test_LOX_manifold = [float(row[3]) for row in test_data]
test_LOX_tank = [float(row[4]) for row in test_data]
test_LOX_venturi = [float(row[5]) for row in test_data]
test_IPA_tank = [float(row[6]) for row in test_data]

def split_tests(time_data,
                load_cell_data,
                p_chamber,
                p_LOX_manifold,
                p_LOX_tank,
                p_LOX_venturi,
                p_IPA_tank,
                load_cell_threshold=100,
                min_duration=0.5,
                max_duration=15,
                hysteresis=50,
                baseline_samples=1000):
    """
    Identify test pulses based on load_cell data exceeding a critical threshold.
    
    A test begins when load_cell exceeds load_cell_threshold and ends when it
    drops back below (threshold - hysteresis).
    
    For each test, baseline is calculated by averaging the baseline_samples 
    points before the test start.
    
    Returns a list of dicts:
    - 'padded_indices': full start/end indices (with padding)
    - 'core_indices': core start/end indices (actual test)
    - 'load_cell_peak': peak load cell value during test
    - 'baselines': dict with baseline values for each sensor
    """
    tests = []
    in_test = False
    core_start = 0  # set when a test starts
    load_cell_peak = None
    
    time_data = np.asarray(time_data)
    load_cell_data = np.asarray(load_cell_data)
    p_chamber = np.asarray(p_chamber)
    p_LOX_manifold = np.asarray(p_LOX_manifold)
    p_LOX_tank = np.asarray(p_LOX_tank)
    p_LOX_venturi = np.asarray(p_LOX_venturi)
    p_IPA_tank = np.asarray(p_IPA_tank)

    for i in range(len(load_cell_data)):
        lc = load_cell_data[i]

        # ---- Start test ----
        if not in_test and lc >= load_cell_threshold:
            in_test = True
            core_start = i
            load_cell_peak = lc
            start_time = time_data[i]

        elif in_test:
            load_cell_peak = max(load_cell_peak, lc)

            # ---- End test ----
            if lc < (load_cell_threshold - hysteresis) or i == len(load_cell_data) - 1:
                core_end = i
                elapsed = time_data[core_end] - time_data[core_start]
                baud_rate = (core_end - core_start) / elapsed

                # Padded region
                start_idx = max(0, core_start - round(baud_rate))
                end_idx = min(len(time_data) - 1, core_end + round(baud_rate))

                if min_duration <= elapsed <= max_duration:
                    # Calculate baseline from samples before test start
                    baseline_start = max(0, core_start - baseline_samples)
                    
                    baselines = {
                        'load_cell': np.mean(load_cell_data[baseline_start:core_start]),
                        'p_chamber': np.mean(p_chamber[baseline_start:core_start]),
                        'p_LOX_manifold': np.mean(p_LOX_manifold[baseline_start:core_start]),
                        'p_LOX_tank': np.mean(p_LOX_tank[baseline_start:core_start]),
                        'p_LOX_venturi': np.mean(p_LOX_venturi[baseline_start:core_start]),
                        'p_IPA_tank': np.mean(p_IPA_tank[baseline_start:core_start])
                    }
                    
                    tests.append({
                        "padded_indices": range(start_idx, end_idx + 1),
                        "core_indices": range(core_start, core_end + 1),
                        "load_cell_peak": load_cell_peak,
                        "baselines": baselines
                    })

                in_test = False
                load_cell_peak = None

    return tests

tests = split_tests(test_time, test_thrust, test_chamber, test_LOX_manifold, test_LOX_tank, test_LOX_venturi, test_IPA_tank)

c_lbfN = 4.44822162     # [N/lbf]
test_thrust_N = list(np.array(test_thrust) * c_lbfN)

i = 1

plt.figure(figsize=(12, 8))
plt.grid(True)
plt.title(f'Thrust vs Time - Hotfire Attempt #{i+1} - 11/23/25', pad=12)
plt.xlabel('Time since dataset start [s]', labelpad=12)
plt.ylabel('Thrust [N]', labelpad=12)
# plt.axvline(test_time[tests[i]['core_indices'][0]], color='red')
# plt.axvline(test_time[tests[i]['core_indices'][-1]], color='red')
plt.plot(test_time[tests[i]['padded_indices'][0]:tests[i]['padded_indices'][-1]], test_thrust_N[tests[i]['padded_indices'][0]:tests[i]['padded_indices'][-1]], color='black', linestyle='-')
plt.savefig(f'2025-11-23_Hotfire_#{i+1}_Thrust_Time_Curve.png', dpi=100)
plt.show()

plt.figure(figsize=(12, 8))
plt.grid(True)
plt.title(f'Pressure vs Time - Hotfire Attempt #{i+1} - 11/23/25', pad=12)
plt.xlabel('Time since dataset start [s]', labelpad=12)
plt.ylabel('Pressure [psi]', labelpad=12)
plt.plot(test_time[tests[i]['padded_indices'][0]:tests[i]['padded_indices'][-1]], test_chamber[tests[i]['padded_indices'][0]:tests[i]['padded_indices'][-1]], label='Combustion Chamber')
plt.plot(test_time[tests[i]['padded_indices'][0]:tests[i]['padded_indices'][-1]], test_LOX_manifold[tests[i]['padded_indices'][0]:tests[i]['padded_indices'][-1]], label='LOX manifold')
plt.plot(test_time[tests[i]['padded_indices'][0]:tests[i]['padded_indices'][-1]], test_LOX_tank[tests[i]['padded_indices'][0]:tests[i]['padded_indices'][-1]], label='LOX tank')
plt.plot(test_time[tests[i]['padded_indices'][0]:tests[i]['padded_indices'][-1]], test_LOX_venturi[tests[i]['padded_indices'][0]:tests[i]['padded_indices'][-1]], label='LOX venturi')
plt.plot(test_time[tests[i]['padded_indices'][0]:tests[i]['padded_indices'][-1]], test_IPA_tank[tests[i]['padded_indices'][0]:tests[i]['padded_indices'][-1]], label='IPA tank')
plt.legend()
plt.savefig(f'2025-11-23_Hotfire_#{i+1}_Pressure_Time_Curves.png', dpi=100)
plt.show()

avg_thrust = np.average(test_thrust_N[tests[i]['core_indices'][0]:tests[i]['core_indices'][-1]])
t_test = test_time[tests[i]['core_indices'][-1]] - test_time[tests[i]['core_indices'][0]]
total_impulse = avg_thrust * t_test
m_dot_total_2 = 1.1730      # [kg/s], from backsolving system pressure model
g = 9.81                    # [m/s^2]
isp_2 = total_impulse / (m_dot_total_2 * t_test * g)
print(f'Hotfire Attempt #{i+1}\nAverage Thrust: {round(avg_thrust, 2)} [N]\nTotal Impulse: {round(total_impulse)} [N-s]\nSpecific Impulse (Test 2 only): {round(isp_2)} [s]')

c_inm = 0.0254

i = 1

eng_time = list(np.array(test_time[tests[i]['core_indices'][0]:tests[i]['core_indices'][-1]]) - test_time[tests[i]['core_indices'][0]])
eng_thrust = test_thrust_N[tests[i]['core_indices'][0]:tests[i]['core_indices'][-1]]

# Calculate burn time
burn_time = test_time[tests[i]['core_indices'][-1]] - test_time[tests[i]['core_indices'][0]]

# Calculate total impulse
total_impulse = np.average(eng_thrust) * burn_time

print(f"Burn Time: {burn_time:.3f} s")
print(f"Total Impulse: {total_impulse:.2f} Ns")

# ---- Motor parameters (EDIT THESE) ----
motor_name = "Flamingo-1 Hotfire #2"
diameter_mm = 4 * c_inm / 1000
length_mm = 3 * c_inm / 1000
propellant_mass = m_dot_total_2 * burn_time
total_mass = propellant_mass + 20               # very rough number including all fluid components (COPV, tanks, valves, lines, TCA)
manufacturer = "WISP"
delay = 0

# Write .eng file
with open("Flamingo-1 Hotfire #2.eng", "w") as f:
    f.write("; Liquid Rocket Motor\n")
    f.write(f"{motor_name} {diameter_mm} {length_mm} {delay} {propellant_mass} {total_mass} {manufacturer}\n")
    
    for t, T in zip(eng_time, eng_thrust):
        f.write(f"{t:.4f} {T:.2f}\n")

print("ENG file created successfully!")