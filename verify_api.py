import requests
import json

try:
    response = requests.post(
        'http://127.0.0.1:5000/generate',
        headers={'Content-Type': 'application/json'},
        data=json.dumps({'ingredients': ['tomato', 'garlic']})
    )
    print(f"Status Code: {response.status_code}")
    print(f"Response: {response.text}")
except Exception as e:
    print(f"Error: {e}")
