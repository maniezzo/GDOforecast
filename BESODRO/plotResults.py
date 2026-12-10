import re # regular expression, I could do without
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

def process_file(filename):
   results = []
   current_params = None
   block = []
   numeric_fields = ["tscen", "tbdro", "assgn", "hndl", "tot"]

   def process_block(params, block):
      if not block:
         return
      row = params.copy()

      # Average numerical fields
      for field in numeric_fields:
         row[field] = np.mean( [float(r[field]) for r in block] )

      # Count nonzero overloads
      for field in ["overloads", "true overloads"]:
         row[field.replace(" ", "_") + "_nonzero"] = sum(
            np.count_nonzero(parse_array(r[field]))
            for r in block
         )

      # Count optimal solutions
      row["n_opt"] = sum( r["status"] == "opt" for r in block )
      results.append(row)
      print(row)

   with open(filename, "r") as f:
      for line in f:
         line = line.strip()

         if not line:
            continue
         if line.startswith("ncust"):
            # Process previous block
            if current_params is not None:
               process_block(current_params, block)

            # New parameter line
            current_params = parse_pairs( line.rstrip("-") )
            block = []

         elif line.startswith("BESO DRO"):
            r = parse_pairs(line)

            # The status field contains "status opt" rather than "status,opt"
            status = re.search(r"status\s+(opt|heu)", line)
            r["status"] = status.group(1) if status else ""
            r["status"] = line.split(",")[7].strip().split()[-1]

            block.append(r)

      # Process last block
      if current_params is not None:
         process_block(current_params, block)

   return pd.DataFrame(results)

# box plot dei risultati per diversi valori di un parametro
def plot_blocks(filename, parameter, variable, block_indices):
    data = defaultdict(list)
    current_value = None
    block_idx = -1

    with open(filename, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Parameter line: beginning of a new block
            if line.startswith("ncust"):
                block_idx += 1
                if block_idx in block_indices:
                    params = parse_pairs(line.rstrip("-"))
                    current_value = float(params[parameter])
                else:
                    current_value = None

            # Result line
            elif line.startswith("BESO DRO"):
                if current_value is not None:
                    results = parse_pairs(line)
                    data[current_value].append( float(results[variable]) )

    # Sort parameter values
    values = sorted(data.keys())
    if not values:
        raise ValueError("No data found for selected blocks")
    box_data = [data[v] for v in values]
    # Draw box plots
    plt.figure(figsize=(9, 5))
    plt.boxplot(
        box_data,
        tick_labels=[f"{v:g}" for v in values],
        showmeans=True
    )
    plt.xlabel(parameter)
    plt.ylabel(variable)
    plt.title(f"{variable} by {parameter}")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
   np.set_printoptions(precision=2, suppress=True)
   pd.options.display.float_format = '{:.2f}'.format
   filename = "../results.csv"
   df = process_file(filename)
   df.to_csv("averages.csv", index=False, float_format="%.2f")
   plot_blocks(filename, "totdispfact", "tbdro", [0,1,2])
   print(df)
