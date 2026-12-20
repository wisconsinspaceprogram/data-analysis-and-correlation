import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
import csv

## Venturi Water Flow Data Analysis
## Author: Andrew Rivedal
## Date: 02/05/2026

def combine_csvs(folder_path, output_path, baseline_samples=10000):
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

    # ----------------------------
    # Auto-detect pressure columns
    # ----------------------------
    pressure_keywords = ['inlet', 'throat', 'outlet']
    pressure_columns = [col for col in combined_df.columns
                        if any(keyword in col for keyword in pressure_keywords)]

    # Baseline correction
    for col in pressure_columns:
        baseline = combined_df[col].iloc[:baseline_samples].mean()
        combined_df[col] = combined_df[col] - baseline

    combined_df.to_csv(output_path, index=False)


# Combine IPA Venturi data
base_path = r'C:\Users\andre\Downloads\Test Data Analysis\Venturi Water Flow Analysis\02-09-26'
IPA_input = os.path.join(base_path, 'IPA Venturi')
IPA_output = os.path.join(IPA_input, 'Combined IPA Venturi Data.csv')
combine_csvs(IPA_input, IPA_output)

# Combine LOX Venturi data
LOX_input = os.path.join(base_path, 'LOX Venturi')
LOX_output = os.path.join(LOX_input, 'Combined LOX Venturi Data.csv')
combine_csvs(LOX_input, LOX_output)

## Extracting relevant data from CSVs
def process_csv(filename):
    example_file = open(filename, encoding="utf-8")
    example_reader = csv.reader(example_file)
    example_data = list(example_reader)
    example_file.close()
    return example_data


# IPA data
IPA_all = process_csv(IPA_output)
IPA_headers = IPA_all[0]
IPA_data = IPA_all[1:]
IPA_time = [float(row[0]) for row in IPA_data]
IPA_inlet = [float(row[1]) for row in IPA_data]
IPA_throat = [float(row[2]) for row in IPA_data]
IPA_outlet = [float(row[3]) for row in IPA_data]

plt.figure()
plt.grid(True)
plt.title('IPA Venturi Data')
plt.xlabel('Time (s)')
plt.ylabel('Pressure (psi)')
plt.plot(IPA_time, IPA_inlet, label='inlet')
plt.plot(IPA_time, IPA_throat, label='throat')
plt.plot(IPA_time, IPA_outlet, label='outlet')
plt.legend()
plt.show()


# LOX data
LOX_all = process_csv(LOX_output)
LOX_data = LOX_all[1:]
LOX_time = [float(row[0]) for row in LOX_data]
LOX_inlet = [float(row[1]) for row in LOX_data]
LOX_throat = [float(row[2]) for row in LOX_data]
LOX_outlet = [float(row[3]) for row in LOX_data]

plt.figure()
plt.grid(True)
plt.title('LOX Venturi Data')
plt.xlabel('Time (s)')
plt.ylabel('Pressure (psi)')
plt.plot(LOX_time, LOX_inlet, label='inlet')
plt.plot(LOX_time, LOX_throat, label='throat')
plt.plot(LOX_time, LOX_outlet, label='outlet')
plt.legend()
plt.show()

def split_tests(time_data,
                p_inlet,
                p_throat,
                p_outlet,
                min_start_pressure=180,
                knockdown_factor=0.4,
                min_duration=2,
                max_duration=30,
                critical_pressure=60,
                min_delta_p=5,
                throat_jump_factor=2.0):
    """
    Identify test pulses in pressure data.
    
    Core start: when inlet drops below drop_threshold (as before)
    Core end: when throat pressure rises above `throat_jump_factor * throat_min`
    
    Returns a list of dicts:
    - 'padded_indices': full start/end indices (with padding)
    - 'core_indices': core start/end indices (actual test)
    - 'peak_pressure': inlet peak pressure before flow
    """
    tests = []
    in_test = False
    peak_pressure = None
    drop_start_idx = core_start = 0  # set when a test starts
    throat_min = min_pressure = 0.0

    time_data = np.asarray(time_data)
    p_inlet = np.asarray(p_inlet)
    p_throat = np.asarray(p_throat)
    p_outlet = np.asarray(p_outlet)

    for i in range(len(p_inlet)):
        pin = p_inlet[i]
        pth = p_throat[i]

        # Detect pressurized system
        if peak_pressure is None:
            if pin >= min_start_pressure:
                peak_pressure = pin
            continue

        if not in_test and pin > peak_pressure:
            peak_pressure = pin

        drop_threshold = peak_pressure * (1 - knockdown_factor)

        # ---- Start test ----
        if not in_test and pin < drop_threshold:
            in_test = True
            drop_start_idx = i
            core_start = i  # beginning of core is inlet drop
            throat_min = pth  # track min throat pressure during core
            min_pressure = pin

        elif in_test:
            min_pressure = min(min_pressure, pin)
            throat_min = min(throat_min, pth)
            elapsed = time_data[i] - time_data[drop_start_idx]

            # ---- Core end based on throat rise ----
            if pth >= throat_jump_factor * throat_min or elapsed > max_duration or i == len(p_inlet) - 1:
                core_end = i

                # Padded region
                start_idx = max(0, core_start - 100)
                end_idx = min(len(time_data) - 1, core_end + 100)
                duration = time_data[end_idx] - time_data[start_idx]

                # Core pressures for validation
                inlet_core = p_inlet[core_start:core_end + 1]
                throat_core = p_throat[core_start:core_end + 1]
                outlet_core = p_outlet[core_start:core_end + 1]

                ordering_valid = (
                    np.mean(inlet_core) > np.mean(outlet_core) and
                    np.mean(outlet_core) > np.mean(throat_core)
                )

                delta_p = np.mean(inlet_core) - np.mean(throat_core)
                flow_valid = delta_p >= min_delta_p

                if (min_duration <= duration <= max_duration and
                    min_pressure >= critical_pressure and
                    ordering_valid and flow_valid):
                    tests.append({
                        "padded_indices": range(start_idx, end_idx + 1),
                        "core_indices": range(core_start, core_end + 1),
                        "peak_pressure": peak_pressure
                    })

                in_test = False
                peak_pressure = None

    return tests



IPA_tests = split_tests(IPA_time, IPA_inlet, IPA_throat, IPA_outlet)

plt.figure()
i = 0
plt.grid(True)
plt.axvline(IPA_time[IPA_tests[i]['core_indices'][0] + 10])
plt.axvline(IPA_time[IPA_tests[i]['core_indices'][-1] - 10])
plt.plot(IPA_time[IPA_tests[i]['padded_indices'][0]:IPA_tests[i]['padded_indices'][-1]], IPA_inlet[IPA_tests[i]['padded_indices'][0]:IPA_tests[i]['padded_indices'][-1]], label='inlet')
plt.plot(IPA_time[IPA_tests[i]['padded_indices'][0]:IPA_tests[i]['padded_indices'][-1]], IPA_throat[IPA_tests[i]['padded_indices'][0]:IPA_tests[i]['padded_indices'][-1]], label='throat')
plt.plot(IPA_time[IPA_tests[i]['padded_indices'][0]:IPA_tests[i]['padded_indices'][-1]], IPA_outlet[IPA_tests[i]['padded_indices'][0]:IPA_tests[i]['padded_indices'][-1]], label='outlet')
plt.legend()
plt.show()


LOX_tests = split_tests(LOX_time, LOX_inlet, LOX_throat, LOX_outlet)

plt.figure()
i = 4
plt.grid(True)
plt.axvline(LOX_time[LOX_tests[i]['core_indices'][0] + 10])
plt.axvline(LOX_time[LOX_tests[i]['core_indices'][-1] - 10])
plt.plot(LOX_time[LOX_tests[i]['padded_indices'][0]:LOX_tests[i]['padded_indices'][-1]], LOX_inlet[LOX_tests[i]['padded_indices'][0]:LOX_tests[i]['padded_indices'][-1]], label='inlet')
plt.plot(LOX_time[LOX_tests[i]['padded_indices'][0]:LOX_tests[i]['padded_indices'][-1]], LOX_throat[LOX_tests[i]['padded_indices'][0]:LOX_tests[i]['padded_indices'][-1]], label='throat')
plt.plot(LOX_time[LOX_tests[i]['padded_indices'][0]:LOX_tests[i]['padded_indices'][-1]], LOX_outlet[LOX_tests[i]['padded_indices'][0]:LOX_tests[i]['padded_indices'][-1]], label='outlet')
plt.legend()
plt.show()

c_psiPa = 6894.75729                                                    # [Pa/psi]
rho = 998.2                                                             # [kg/m^3]
mu = 1.002e-3                                                           # [Pa-s]
D_inlet = 0.5 * 0.0254                                                  # [m]
A_inlet = np.pi / 4 * D_inlet**2                                        # [m^2]
t_eff = 5 + (np.pi * 0.40 * 1) / 2                                      # [s]

# LOX stuff
A_LOX_inlet = A_inlet                                                               # [m^2]
D_LOX_throat = 9/32 * 0.0254                                                        # [m]
m_dot_LOX = 5 / t_eff * np.array([1.09, 1.11, 1.22, 1.26, 1.34, 1.46])              # [kg/s]

# IPA stuff
A_IPA_inlet = A_inlet                                                               # [m^2]
D_IPA_throat = 5/16 * 0.0254                                                        # [m]
m_dot_IPA = 5 / t_eff * np.array([1.15, 1.24])                                      # [kg/s]


def compute_cd_Re_venturi(tests, p_inlet, p_throat, mass_flow, A_inlet, D_throat, rho=rho, mu=mu, edge_trim=10):
    """
    Compute discharge coefficient (Cd) and Reynolds number (Re) for a venturi
    using core pressure data, trimming the edges of the core to avoid transients.
    
    Parameters:
    - tests: list of dicts from split_tests (each with 'core_indices')
    - p_inlet: array of inlet pressures [psi]
    - p_throat: array of throat pressures [psi]
    - mass_flow: list/array of actual mass flow per test [kg/s]
    - A_inlet: venturi inlet cross-sectional area [m^2]
    - D_throat: venturi throat diameter [m]
    - rho: fluid density [kg/m^3]
    - edge_trim: number of points to ignore at start/end of core
    
    Returns:
    - List of Cd and Re values, one per test
    """
    cds = []
    Res = []

    for i, test in enumerate(tests):
        core_idx = list(test["core_indices"])
        if edge_trim != 0:
            if len(core_idx) <= 2 * edge_trim:
                trimmed_idx = core_idx  # core too short to trim
            else:
                trimmed_idx = core_idx[edge_trim:-edge_trim]
        else:
            trimmed_idx = core_idx


        # Mean pressures (static) in Pa
        p_in_core = np.mean(np.array(p_inlet)[trimmed_idx]) * c_psiPa
        p_th_core = np.mean(np.array(p_throat)[trimmed_idx]) * c_psiPa
        delta_p = p_in_core - p_th_core

        # Ideal mass flow through venturi
        A_throat = np.pi / 4 * D_throat**2
        m_dot_ideal = A_inlet * A_throat * np.sqrt(2 * rho * delta_p) / np.sqrt(A_inlet**2 - A_throat**2)

        # Actual mass flow
        m_dot_actual = mass_flow[i]

        # Discharge coefficient
        cd = m_dot_actual / m_dot_ideal
        cds.append(cd)

        # Reynolds number
        Re = m_dot_actual / mu * (D_throat / A_throat)
        Res.append(Re)

    return cds, Res

LOX_cds, LOX_Res = compute_cd_Re_venturi(LOX_tests, LOX_inlet, LOX_throat, m_dot_LOX, A_LOX_inlet, D_LOX_throat)
IPA_cds, IPA_Res = compute_cd_Re_venturi(IPA_tests, IPA_inlet, IPA_throat, m_dot_IPA, A_IPA_inlet, D_IPA_throat)

plt.figure()
plt.grid(True)
plt.title('Cd vs Re')
plt.xlabel('Reynolds Number [-]')
plt.ylabel('Cd [-]')
plt.scatter(LOX_Res, LOX_cds, label='LOX')
plt.scatter(IPA_Res, IPA_cds, label='IPA')
plt.legend()
plt.show()