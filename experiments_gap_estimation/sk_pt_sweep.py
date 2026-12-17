import os
import shlex
import sys
from itertools import product
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from simple_slurm import Slurm

"""
parameters we want to sweep over?

- number of temperatures
- beta initial? maybe not
- gamma initial
- path trajectory

for each combination:
- multiple hamiltonians
- multiple test operators for each hamiltonian

game plan:

- sweep over some smaller sizes to complete validation (16 qubits or less)
- decide on what trajectory to use for larger sizes
- also how to decide the number of temperatures based on system size
"""

full_run_name = "sk_pt_linear_only_with_cutoff"


def generate_task_list():

    # trial version
    # beta_min = 0.0625
    # gamma_max = 1.0
    # k_max = 4
    # n_qubits_range = [4, 8]
    # n_temperatures_range = [4, 10, 20, 40]
    # gamma_min_range = [0.01, 1.0]
    # path_trajectory_range = ["linear", "geometric-linear", "linear-geometric"]
    # beta_max_range = np.geomspace(1.0, 2.0, 2)
    # n_hamiltonians_per = 2
    # n_test_ops_per_hamiltonian = 2

    # # final validation run (?)
    # beta_min = 0.0625
    # gamma_max = 1.0
    # k_max = 4
    # n_qubits_range = [4, 8, 12, 16]
    # n_temperatures_range = [4, 10, 20, 40]
    # gamma_min_range = [0.01, 0.5, 1.0]
    # path_trajectory_range = ["linear", "geometric-linear", "linear-geometric"]
    # beta_max_range = np.geomspace(1.0, 16.0, 5)
    # n_hamiltonians_per = 4
    # n_test_ops_per_hamiltonian = 1

    # all_params = [
    #     n_qubits_range,
    #     n_temperatures_range,
    #     gamma_min_range,
    #     path_trajectory_range,
    #     beta_max_range,
    # ]

    beta_min = 0.1
    gamma_max = 1.0
    k_max = 4
    n_qubits_range = [4, 8, 12, 16]
    n_temperatures_range = [40]
    gamma_min_range = [0.01, 1.0]
    path_trajectory_range = ["linear"]
    beta_max_range = np.geomspace(1.0, 16.0, 5)
    n_hamiltonians_per = 4
    n_test_ops_per_hamiltonian = 1

    all_params = [
        n_qubits_range,
        n_temperatures_range,
        gamma_min_range,
        path_trajectory_range,
        beta_max_range,
    ]

    tasks = []

    prod = product(*all_params)

    for n_qubits, n_temperatures, gamma_min, path_trajectory, beta_max in prod:
        for h_seed_shift in range(n_hamiltonians_per):
            for o_seed_shift in range(n_test_ops_per_hamiltonian):
                name = f"{full_run_name}/sweep_N{n_qubits}_b{beta_max:.3f}_g{gamma_min:.3f}_op{o_seed_shift}_t{h_seed_shift}_T{n_temperatures}_tr{path_trajectory}"
                params = {
                    "name": name,
                    "n-qubits": n_qubits,
                    "hamiltonian-random-seed": 42,
                    "test-operator-random-seed": 1000 + o_seed_shift,
                    "beta-min": beta_min,
                    "gamma-min": float(gamma_min),
                    "beta-max": float(beta_max),
                    "gamma-max": gamma_max,
                    "k-max": k_max,
                    "n-temperatures": n_temperatures,
                    "n-procs": 40,
                    "n-feedback-loops": 10,
                    "measure-speedup": True,
                    "validate-final-run": True,
                    "autocorr-steps": 10000,
                    "t-exchanges-per-iteration": 10000,
                    "exchanges-per-iteration": 10000,
                    "schedule-type": path_trajectory,
                    "cutoff": float(2 * 24 * 60 * 60),
                }

                # Assemble command-line arguments dynamically
                cmd_args = []
                for key, val in params.items():
                    if val is None or val is False:
                        continue
                    flag = f"--{key}"
                    if isinstance(val, bool):
                        cmd_args.append(flag)
                    else:
                        cmd_args.append(f"{flag} {shlex.quote(str(val))}")

                exec_cmd = f"python3 -u sk_pt_driver.py {' '.join(cmd_args)}"
                tasks.append(exec_cmd)

    return tasks


if __name__ == "__main__":
    load_dotenv()
    scratch_dir = Path(os.getenv("SCRATCH_DIR", "."))
    task_file = scratch_dir / "sk_pt_sweep_tasks.txt"

    if task_file.exists():
        response = input("task file already exists. redo? (y/n)")
        if response != "y":
            print("aborting")
            sys.exit(1)

    # 1. Write all 1,000,000 commands to a text file
    tasks = generate_task_list()
    with open(task_file, "w") as f:
        f.writelines(task + "\n" for task in tasks)

    # 2. Submit a SINGLE job array
    total_jobs = len(tasks)

    s = Slurm(
        job_name=f"{full_run_name}",
        nodes=2,
        exclusive=True,
        partition="albash",
        time="5-00:00:00",
        # %A is the array job ID, %a is the specific task ID
        output=f"{scratch_dir}/pt_logs/sweep_%A_%a.out",
        error=f"{scratch_dir}/pt_logs/sweep_%A_%a.err",
        # This tells SLURM: run tasks 1 through total_jobs, maximum 500 at a time
        array=f"1-{total_jobs}%4",
    )

    s.add_cmd("source venv/bin/activate")
    # Bash magic: read the specific line from the text file corresponding to the array ID
    s.add_cmd(f'CMD=$(sed -n "${{SLURM_ARRAY_TASK_ID}}p" {task_file})')
    # Execute that specific line
    s.add_cmd("$CMD")

    print(f"Submitting 1 array job to process {total_jobs} tasks.")
    main_array = s.sbatch()
    print("Successful")

    s1 = Slurm(
        job_name="process_pt_sweep",
        nodes=1,
        ntasks_per_node=4,
        partition="albash",
        time="00:10:00",
        output=f"{scratch_dir}/pt_logs/process_sweep.out",
        error=f"{scratch_dir}/pt_logs/process_sweep.err",
        dependency={"afterany": main_array},
    )

    s1.add_cmd("source venv/bin/activate")
    s1.add_cmd(
        f"python3 -u process_pt_sweep.py --sweep-dir {scratch_dir / f'{full_run_name}'} --drop-long-strings"
    )
    print("Submitting processing script")
    s1.sbatch()
    print("Successful")
