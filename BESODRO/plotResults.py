import re  # regular expression, I could do without
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict


# Extract comma-separated key/value pairs
def parse_pairs(line):
    fields = line.strip().split(",")
    return {
        fields[i].strip(): fields[i + 1].strip()
        for i in range(0, len(fields) - 1, 2)
    }


# Convert '[0. 1. 0.]' into a numpy array.
def parse_array(s):
    return np.fromstring(s.strip("[]"), sep=" ")


def extract_line_variable(results, variable):
    key = variable if variable in results else variable.replace("_", " ")
    if key not in results:
        raise KeyError(f"Variable '{variable}' not found in result line")

    raw = str(results[key]).strip()
    if raw.startswith("[") and raw.endswith("]"):
        arr = parse_array(raw)
        return float(np.sum(np.abs(arr) >= 0.001))
    return float(raw)


def parse_param_key(val_str):
    s = val_str.strip()
    try:
        return (0, float(s), s)
    except ValueError:
        return (1, 0.0, s)


def parse_result(line, previous_tbdro):
    r = parse_pairs(line)
    cumulative_tbdro = float(r["tbdro"])
    r["tbdro"] = cumulative_tbdro - previous_tbdro
    return r, cumulative_tbdro


def process_file(filename):
    results = []
    groups = defaultdict(list)
    configurations = {}
    current_key = None
    numeric_fields = ["tscen", "tbdro", "assgn", "hndl", "tot"]
    std_fields = ["tbdro", "tot"]

    def process_block(params, block):
        if not block:
            return
        row = params.copy()

        # Average numerical fields, and compute sample std for tbdro and tot
        for field in numeric_fields:
            values = [float(r[field]) for r in block]
            row[field] = np.mean(values)
            if field in std_fields:
                row[f"{field}_std"] = np.std(values, ddof=1)

        # Average per-line count of values differing from 0 by at least 0.001
        for field in ["overloads", "true overloads"]:
            row[field.replace(" ", "_")] = np.mean([
                np.sum(np.abs(parse_array(r[field])) >= 0.001)
                for r in block
            ])

        # Count optimal solutions
        row["n_opt"] = sum(r["status"] == "opt" for r in block)
        row["n_tests"] = len(block)
        results.append(row)
        print(row)

    with open(filename, "r") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue
            if line.startswith("ncust"):
                previous_tbdro = 0.0
                params = parse_pairs(line.rstrip("-"))
                current_key = tuple(sorted(params.items()))
                configurations.setdefault(current_key, params)

            elif line.startswith("BESO DRO") and current_key is not None:
                r, previous_tbdro = parse_result(line, previous_tbdro)
                r["status"] = line.split(",")[7].strip().split()[-1]
                groups[current_key].append(r)

    for key, block in groups.items():
        process_block(configurations[key], block)

    return pd.DataFrame(results)


# Box plot of results for different values of a parameter over selected block indices
def plot_blocks(filename, parameter, variable, block_indices):
    selected = set(block_indices)
    data = defaultdict(list)
    current_key = None
    block_idx = -1

    with open(filename, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Parameter line: beginning of a new block
            if line.startswith("ncust"):
                block_idx += 1
                previous_tbdro = 0.0
                if block_idx in selected:
                    params = parse_pairs(line.rstrip("-"))
                    if parameter not in params:
                        raise KeyError(f"Parameter '{parameter}' not found in block {block_idx}")
                    current_key = parse_param_key(params[parameter])
                else:
                    current_key = None

            # Result line
            elif line.startswith("BESO DRO"):
                if current_key is not None:
                    results, previous_tbdro = parse_result(line, previous_tbdro)
                    data[current_key].append(extract_line_variable(results, variable))

    if not data:
        raise ValueError(f"No data found for selected blocks: {block_indices}")

    sorted_keys = sorted(data.keys())
    box_data = [data[k] for k in sorted_keys]
    labels = [k[2] if k[0] == 1 else f"{k[1]:g}" for k in sorted_keys]

    # Draw box plots
    plt.figure(figsize=(9, 5))
    plt.boxplot(
        box_data,
        tick_labels=labels,
        showmeans=True
    )
    plt.xlabel(parameter)
    plt.ylabel(variable)
    plt.title(f"{variable} by {parameter}")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"fig/{variable} by {parameter}.eps", format='eps')
    plt.show()

if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True)
    pd.options.display.float_format = "{:.2f}".format
    filename = "../results.csv"
    df = process_file(filename)
    df.to_csv("averages.csv", index=False, float_format="%.2f")
    plot_blocks(filename, "ncust", "true_overloads", [0, 19, 20])
    plot_blocks(filename, "b", "true_overloads", [1, 11, 12, 13])
    plot_blocks(filename, "gamma", "tbdro", [3, 4, 5])
    plot_blocks(filename, "mu", "tbdro", [14, 15, 16])
    plot_blocks(filename, "kappa", "true_overloads", [17, 18, 1])
    plot_blocks(filename, "m", "tbdro", [6, 1, 7])
    plot_blocks(filename, "d", "tbdro", [8, 1, 9])
    plot_blocks(filename, "totdispfact", "assgn", [0, 1, 2])
    plot_blocks(filename, "totdispfact", "assgn", [0, 1, 2])
    print("fine")
