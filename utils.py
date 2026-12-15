import json
from pathlib import Path
# This function reads JSON file with example payload.
def load_payload(file_path):
    try:
        with open(file_path,"r") as file:
            return json.load(file)
    except FileNotFoundError:
        print(f"Payload File Not Found:{file_path}")
        raise
