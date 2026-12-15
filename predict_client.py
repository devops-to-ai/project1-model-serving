'''
Write predict_client.py yourself. This is the spec, not the code:
1.  A function load_payload(path) that reads a JSON file (sample.json, with the example payload) and returns a dict.
2.  A function get_prediction(payload, url) that sends a POST with requests.post(..., json=payload, timeout=5) and returns the response as a dict.
3.  Handle the failures: requests.exceptions.ConnectionError (API down), a non-200 status (use response.raise_for_status()), and a missing file.
4.  A main() function that prints Default probability: 0.xx -> prediction, and the standard if __name__ == "__main__": block.
5.  Stretch: move load_payload into utils.py and import it. This practises modules.

'''
import json
from pathlib import Path
import requests

# This function reads JSON file with example payload.
def load_payload(file_path):
    try:
        with open(file_path,"r") as file:
            return json.load(file)
    except FileNotFoundError:
        print(f"Payload File Not Found:{file_path}")
        raise


def get_prediction(payload, url):
    # This function sends POST with request.post(.., json=payload).
    try:
        response = requests.post(url, json=payload, timeout=5)
        #if response.status_code == 422:
        #    print(response.json())  # Shows which field FastAPI rejected
        response.raise_for_status() # Raises an error for non 200 response
        return response.json() 
    except requests.exceptions.ConnectionError:
        print(f"Couldn't connect to API server")
        raise


def main():
    payload =load_payload("sample.json")
    result = get_prediction(payload,"http://localhost:8000/predict")
    #print(result)
    probability = result['default_probability']
    prediction = result['prediction']
    #print(prediction)
    print(f"Default probability: {probability:.2f} -> {prediction}")


if __name__ == "__main__":
    main()

        
    