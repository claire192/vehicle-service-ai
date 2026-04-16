from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import sys
import os

app = Flask(__name__)
CORS(app)

# connect AI model
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "ai_model"))
from model import model

@app.route('/')
def home():
    return "API is working"

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        input_data = pd.DataFrame([{
            "current_mileage": float(data["current_mileage"]),
            "last_service": float(data["last_service"]),
            "months_since_service": float(data["months_since_service"]),
            "avg_monthly_km": float(data["avg_monthly_km"])
        }])

        prediction = model.predict(input_data)[0]

        return jsonify({
            "next_service_km": round(float(prediction), 2),
            "risk_level": "Medium 🟡"
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        })

if __name__ == "__main__":
    print("Server starting...")
    app.run(debug=True)


import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)