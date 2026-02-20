from flask import Flask, render_template, request, jsonify
import pickle
import pandas as pd

app = Flask(__name__)

# Load model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Load cleaned data
car_data = pd.read_csv("car_price_cleaned.csv")

# Extract dropdown data
companies = sorted(car_data["company"].unique())

@app.route("/")
def home():
    return render_template(
        "index.html",
        companies=companies
    )

# API to get models based on company
@app.route("/get_models", methods=["POST"])
def get_models():
    company = request.json["company"]
    models = sorted(
        car_data[car_data["company"] == company]["name"].unique()
    )
    return jsonify(models)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_df = pd.DataFrame({
            "name": [request.form["name"]],
            "company": [request.form["company"]],
            "year": [int(request.form["year"])],
            "kms_driven": [int(request.form["kms_driven"])],
            "fuel_type": [request.form["fuel_type"]]
        })

        prediction = model.predict(input_df)[0]

        return render_template(
            "index.html",
            companies=companies,
            prediction_text=f"₹ {round(prediction, 2):,}"
        )

    except:
        return render_template(
            "index.html",
            companies=companies,
            prediction_text="⚠️ Invalid input. Please try again."
        )

if __name__ == "__main__":
    app.run(debug=True)
