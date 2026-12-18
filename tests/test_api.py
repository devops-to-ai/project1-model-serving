import pytest

from app.main import CreditApplication


def test_health(client):
    response = client.get('/health')
    assert response.status_code == 200
    assert response.json() == {'status': 'ok', 'model_loaded': True}


def test_predict_returns_probability(client, payload):
    response = client.post('/predict', json=payload)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body['default_probability'] <= 1.0
    assert body['prediction'] in (0, 1)


def test_missing_field_is_rejected(client, payload):
    del payload['AGE']
    assert client.post('/predict', json=payload).status_code == 422


@pytest.mark.parametrize(
    'field, value',
    [('AGE', 5), ('AGE', 150), ('LIMIT_BAL', -1), ('PAY_AMT1', -10)],
)
def test_invalid_values_are_rejected(client, payload, field, value):
    payload[field] = value
    assert client.post('/predict', json=payload).status_code == 422


def test_sample_matches_api_schema(payload):
    assert set(payload) == set(CreditApplication.model_fields)
<<<<<<< HEAD
=======

def test_metrics_endpoint_exposes_model_metrics(client, payload):
    client.post('/predict', json=payload)
    body = client.get('/metrics').text
    assert 'api_requests_total' in body
    assert 'model_default_probability_bucket' in body
>>>>>>> e155818 (Day 5: Monitoring Setup)
