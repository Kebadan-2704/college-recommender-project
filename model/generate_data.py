# model/generate_data.py
import pandas as pd
import numpy as np
from pathlib import Path
import argparse

DEFAULT_NUM_ROWS_PER_STREAM = 1000 # Generate data for each stream

np.random.seed(42)

TIERS = ["Tier 3", "Tier 2", "Tier 1"]

# --- Engineering Logic ---
def calculate_cutoff_eng(physics, chemistry, math):
    return physics + chemistry + (math * 2) # Max 400

def assign_tier_eng(cutoff):
    if cutoff >= 300: return "Tier 1"
    elif cutoff >= 220: return "Tier 2"
    else: return "Tier 3"

def make_engineering_row():
    physics = np.random.randint(40, 101)
    chemistry = np.random.randint(40, 101)
    math = np.random.randint(40, 101)
    cutoff = calculate_cutoff_eng(physics, chemistry, math)
    tier = assign_tier_eng(cutoff)
    return {
        "stream": "Engineering",
        "physics_score": physics, "chemistry_score": chemistry, "math_score": math,
        "biology_score": None, "history_score": None, "economics_score": None, # Non-relevant scores
        "cutoff_score": cutoff, "recommended_tier": tier
    }

# --- Medical Logic (Example) ---
def calculate_cutoff_med(biology, physics, chemistry):
     return biology + physics + chemistry # Max 300

def assign_tier_med(cutoff):
    if cutoff >= 250: return "Tier 1"
    elif cutoff >= 180: return "Tier 2"
    else: return "Tier 3"

def make_medical_row():
    biology = np.random.randint(50, 101)
    physics = np.random.randint(40, 101)
    chemistry = np.random.randint(40, 101)
    cutoff = calculate_cutoff_med(biology, physics, chemistry)
    tier = assign_tier_med(cutoff)
    return {
        "stream": "Medical",
        "physics_score": physics, "chemistry_score": chemistry, "math_score": None,
        "biology_score": biology, "history_score": None, "economics_score": None,
        "cutoff_score": cutoff, "recommended_tier": tier
    }

# --- Arts Logic (Example) ---
def calculate_cutoff_arts(history, economics):
    return history + economics # Max 200

def assign_tier_arts(cutoff):
    if cutoff >= 160: return "Tier 1"
    elif cutoff >= 120: return "Tier 2"
    else: return "Tier 3"

def make_arts_row():
    history = np.random.randint(40, 101)
    economics = np.random.randint(40, 101)
    cutoff = calculate_cutoff_arts(history, economics)
    tier = assign_tier_arts(cutoff)
    return {
        "stream": "Arts",
        "physics_score": None, "chemistry_score": None, "math_score": None,
        "biology_score": None, "history_score": history, "economics_score": economics,
        "cutoff_score": cutoff, "recommended_tier": tier
    }

# --- Generate Combined CSV ---
def generate_csv(out_path="data/college_data_multi_stream.csv", rows_per_stream=DEFAULT_NUM_ROWS_PER_STREAM):
    """Generates and saves the combined synthetic dataset for all streams."""
    Path("data").mkdir(parents=True, exist_ok=True)
    all_rows = []
    print(f"Generating {rows_per_stream} rows for Engineering...")
    all_rows.extend([make_engineering_row() for _ in range(rows_per_stream)])
    print(f"Generating {rows_per_stream} rows for Medical...")
    all_rows.extend([make_medical_row() for _ in range(rows_per_stream)])
    print(f"Generating {rows_per_stream} rows for Arts...")
    all_rows.extend([make_arts_row() for _ in range(rows_per_stream)])

    df = pd.DataFrame(all_rows)
    # Reorder columns for clarity
    cols_order = ['stream', 'physics_score', 'chemistry_score', 'math_score', 'biology_score',
                  'history_score', 'economics_score', 'cutoff_score', 'recommended_tier']
    df = df[cols_order]
    df.to_csv(out_path, index=False)
    total_rows = len(all_rows)
    print(f"✅ Saved combined synthetic dataset ({total_rows} rows) to {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Multi-Stream Synthetic College Data")
    parser.add_argument("--rows_per_stream", type=int, default=DEFAULT_NUM_ROWS_PER_STREAM,
                        help="Number of data rows to generate per stream.")
    args = parser.parse_args()
    generate_csv(rows_per_stream=args.rows_per_stream)