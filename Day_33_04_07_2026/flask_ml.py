import flask
from flask import Flask, request, jsonify
import pickle
import numpy as np
import requests # 1. Import the requests library

# Load trained model
with open("linear_model.pkl", "rb") as f:
    model = pickle.load(f)

my_app = Flask(__name__)

@my_app.route("/")
def hello():
    return "welcome to my program"

@my_app.route("/login")
def login():
    return "welcome to my login page"

@my_app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    '''data = {
        "year": [2000, 2001, 2002, 2003, 2004],
        "price": [1000, 2000, 3000, 4000, 5000]  # y = 2x (perfect lin
    }'''
    if not data or "year" not in data:
        return (
            jsonify({"error": "Please provide JSON body with key 'year'"}),
            400,
        )

    x_value = float(data["year"])
    prediction = model.predict(np.array([[x_value]]))[0]

    return jsonify({"input": x_value, "prediction": prediction})

def send_post_request():
    url = "http://127.0.0.1:5000/predict"

    # The data payload you want to send to the POST endpoint
    payload = {
        "features": [1.5, 2.3, 3.1]
    }

    # Sending the POST request with JSON data
    response = requests.post(url, json=payload)

    # Print the response from the server
    print("Status Code:", response.status_code)
    print("Response JSON:", response.json())

if __name__ == '__main__':
    my_app.run()
