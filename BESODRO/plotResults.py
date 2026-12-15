from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import itertools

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



def parse_param_key_typed(val_str):
    """Parse parameter value into a comparable typed key."""
    s = val_str.strip()
    try:
        return (0, float(s), s)
    except ValueError:
        return (1, 0.0, s)


def read_blocks(filename):
    """
    Read results.csv and return a list of blocks.
    Each block is a dict with:
      - 'params': dict of parameter name -> string value (from header line)
      - 'results': list of raw result lines (strings)
      - 'block_idx': sequential index of the block as encountered
    """
    blocks = []
    current_params = None
    current_results = []
    block_idx = -1

    with open(filename, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("ncust"):
                # Start a new block
                if current_params is not None:
                    blocks.append({
                        "params": current_params,
                        "results": current_results,
                        "block_idx": block_idx,
                    })
                current_params = parse_pairs(line.rstrip("-"))
                current_results = []
                block_idx += 1
            elif line.startswith("BESO DRO"):
                current_results.append(line)

    # Append the last block
    if current_params is not None:
        blocks.append({
            "params": current_params,
            "results": current_results,
            "block_idx": block_idx,
        })

    return blocks


def block_signature(params):
    """
    Return a hashable signature for a block's parameters, with typed values
    so that numeric comparisons work (e.g., 0.5 == 0.50).
    """
    return tuple(sorted((k, parse_param_key_typed(v)) for k, v in params.items()))


def merge_blocks_by_params(blocks):
    """
    Merge blocks that have identical parameter configurations.
    Returns a dict: signature -> {'params': params_dict, 'results': [raw lines], 'block_indices': [...]}
    """
    merged = {}
    for blk in blocks:
        sig = block_signature(blk["params"])
        if sig not in merged:
            merged[sig] = {
                "params": blk["params"],
                "results": [],
                "block_indices": [],
            }
        merged[sig]["results"].extend(blk["results"])
        merged[sig]["block_indices"].append(blk["block_idx"])
    return merged


def find_varying_parameters(blocks_merged):
    """
    Given a list of merged blocks (each with a 'params' dict), find groups of blocks
    that differ in exactly one parameter (all other parameters identical).

    Returns a list of groups. Each group is a dict:
      - 'varying_param': name of the parameter that varies
      - 'fixed_params': dict of the common (fixed) parameters
      - 'entries': list of (param_value_str, block_data) sorted by param value
    """
    # Collect all parameter names
    all_keys = set()
    for blk in blocks_merged:
        all_keys.update(blk["params"].keys())
    all_keys = sorted(all_keys)

    # For each possible varying parameter, group blocks by the remaining parameters
    groups = []
    for varying in all_keys:
        fixed_groups = defaultdict(list)
        for blk in blocks_merged:
            p = blk["params"]
            fixed_key = tuple(
                (k, parse_param_key_typed(p[k]))
                for k in all_keys
                if k != varying
            )
            fixed_groups[fixed_key].append(blk)

        for fixed_key, blk_list in fixed_groups.items():
            if len(blk_list) < 2:
                continue  # Need at least two values to compare
            # Check that the varying parameter actually takes distinct values
            varying_vals = set(
                parse_param_key_typed(b["params"][varying]) for b in blk_list
            )
            if len(varying_vals) < 2:
                continue

            # Build sorted entries by the varying parameter value
            entries = []
            for b in blk_list:
                entries.append((b["params"][varying], b))
            entries.sort(key=lambda e: parse_param_key_typed(e[0]))

            fixed_params = {k: v for k, v in blk_list[0]["params"].items() if k != varying}

            groups.append({
                "varying_param": varying,
                "fixed_params": fixed_params,
                "entries": entries,
            })
    return groups

def extract_line_variable_sum(results, variable):
    """
    Like extract_line_variable, but for array-valued fields returns the SUM
    of the array entries instead of the count of non-negligible entries.
    """
    key = variable if variable in results else variable.replace("_", " ")
    if key not in results:
        raise KeyError(f"Variable '{variable}' not found in result line")

    raw = str(results[key]).strip()
    if raw.startswith("[") and raw.endswith("]"):
        arr = parse_array(raw)
        return float(np.sum(arr))
    return float(raw)

def extract_variable_from_raw_lines(raw_lines, variable, mode="count", normalize_by_n=False):
    """
    From a list of raw 'BESO DRO' lines, extract the value of 'variable'
    for each line (handling the cumulative tbdro subtraction).

    mode:
      - "count": for array fields, count entries with |x| >= 0.001 (default)
      - "sum":   for array fields, return the sum of the entries

    normalize_by_n:
      If True, each extracted value is divided by len(raw_lines). This makes
      configurations with different numbers of test lines comparable, since
      the mean of the box-plot is then the per-test average.
    """
    values = []
    previous_tbdro = None
    n = len(raw_lines)
    for line in raw_lines:
        results, previous_tbdro = parse_result(line, previous_tbdro)
        if mode == "sum":
            v = extract_line_variable_sum(results, variable)
        else:
            v = extract_line_variable(results, variable)
        if normalize_by_n and n > 0:
            v = v / n
        values.append(v)
    return values

def parse_result(line, previous_tbdro):
    r = parse_pairs(line)
    cumulative_tbdro = float(r["tbdro"])
    # If the cumulative value went backwards (or there is no previous value),
    # treat this line as the start of a fresh cumulative series.
    if previous_tbdro is None or cumulative_tbdro < previous_tbdro:
        effective_previous = 0.0
    else:
        effective_previous = previous_tbdro
    r["tbdro"] = cumulative_tbdro - effective_previous
    return r, cumulative_tbdro

def group_label(group):
    """Human-readable label for a group (the fixed params)."""
    items = sorted(group["fixed_params"].items())
    return ", ".join(f"{k}={v}" for k, v in items)

def plot_varying_groups(filename, variables=("tbdro", "assgn", "true_overloads", "tot_overloads")):
    """
    Autonomously identify groups of blocks differing in exactly one parameter
    and plot box-plots for the given variables.
    """
    blocks = read_blocks(filename)
    merged = merge_blocks_by_params(blocks)
    merged_list = list(merged.values())

    groups = find_varying_parameters(merged_list)

    if not groups:
        print("No parameter groups with exactly one varying parameter found.")
        return

    # Map each plotted variable to (source field, extraction mode, normalize_by_n)
    variable_spec = {
        "tbdro":          ("tbdro",          "count", False),
        "assgn":          ("assgn",          "count", False),
        "true_overloads": ("true overloads", "count", False),
        "tot_overloads":  ("true overloads", "sum",   True),
    }

    for group in groups:
        varying = group["varying_param"]
        entries = group["entries"]
        labels = [val for val, _ in entries]
        fixed_str = group_label(group)

        for variable in variables:
            if variable not in variable_spec:
                raise KeyError(f"No spec for variable '{variable}'")
            source_field, mode, normalize = variable_spec[variable]

            data = []
            for val, blk in entries:
                vals = extract_variable_from_raw_lines(
                    blk["results"], source_field,
                    mode=mode, normalize_by_n=normalize,
                )
                data.append(vals)

            plt.figure(figsize=(9, 5))
            plt.boxplot(data, tick_labels=labels, showmeans=True, medianprops={"linewidth": 3})
            plt.xlabel(varying)
            plt.ylabel(variable)
            #plt.title(f"{variable} by {varying}\n(fixed: {fixed_str})", fontsize=9)
            plt.title(f"{variable} by {varying}", fontsize=12)
            plt.grid(axis="y", alpha=0.3)
            plt.tight_layout()
            plt.savefig(
                f"fig/{variable} by {varying}.eps",
                format="eps",
            )
            plt.close()

if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True)
    pd.options.display.float_format = "{:.2f}".format
    filename = "../results.csv"
    plot_varying_groups(filename)