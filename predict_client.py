import requests
from utils import load_payload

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

        
    