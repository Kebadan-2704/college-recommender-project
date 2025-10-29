# model/utils.py
import pickle
from pathlib import Path

def save_pickle(obj, path):
    """Saves a Python object as a pickle file."""
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    with open(path_obj, "wb") as f:
        pickle.dump(obj, f)
    print(f"💾 Saved object to {path}")

def load_pickle(path):
    """Loads a pickle file."""
    path_obj = Path(path)
    with open(path_obj, "rb") as f:
        obj = pickle.load(f)
    print(f"📦 Loaded object from {path}")
    return obj