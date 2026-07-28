import json
import os
import joblib
import pandas as pd
from urllib.parse import parse_qs

MODEL_PATH = os.path.join(os.path.dirname(__file__), "car_prediction_model.pkl")


def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None


MODEL = load_model()


def build_html(message=""):
    return f"""
    <!doctype html>
    <html>
      <head>
        <meta charset=\"utf-8\" />
        <title>Car Price Prediction</title>
        <style>
          body {{ font-family: Arial, sans-serif; margin: 2rem; }}
          form {{ max-width: 480px; display: grid; gap: 0.75rem; }}
          input, select {{ padding: 0.6rem; }}
          button {{ padding: 0.7rem 1rem; cursor: pointer; }}
          .result {{ margin-top: 1rem; padding: 1rem; background: #f8f9fa; }}
        </style>
      </head>
      <body>
        <h1>Car Price Prediction</h1>
        <p>Submit a few details to estimate the car price.</p>
        <form method=\"post\" action=\"/predict\">
          <label>Year <input type=\"number\" name=\"year\" value=\"2015\" required /></label>
          <label>Present Price <input type=\"number\" step=\"0.1\" name=\"present_price\" value=\"5\" required /></label>
          <label>Kms Driven <input type=\"number\" name=\"kms_driven\" value=\"50000\" required /></label>
          <label>Fuel Type
            <select name=\"fuel_type\">
              <option value=\"Petrol\">Petrol</option>
              <option value=\"Diesel\">Diesel</option>
              <option value=\"CNG\">CNG</option>
            </select>
          </label>
          <label>Seller Type
            <select name=\"seller_type\">
              <option value=\"Dealer\">Dealer</option>
              <option value=\"Individual\">Individual</option>
            </select>
          </label>
          <label>Transmission
            <select name=\"transmission\">
              <option value=\"Manual\">Manual</option>
              <option value=\"Automatic\">Automatic</option>
            </select>
          </label>
          <label>Owner <input type=\"number\" name=\"owner\" value=\"1\" required /></label>
          <button type=\"submit\">Predict</button>
        </form>
        {message}
      </body>
    </html>
    """


def predict_price(payload):
    if MODEL is None:
        raise RuntimeError("Model file is missing")

    fuel_mapping = {"Petrol": 0, "Diesel": 1, "CNG": 2}
    seller_mapping = {"Dealer": 0, "Individual": 1}
    transmission_mapping = {"Manual": 0, "Automatic": 1}

    input_data = pd.DataFrame([{
        "Year": int(payload.get("year", 2015)),
        "Present_Price": float(payload.get("present_price", 5.0)),
        "Kms_Driven": int(payload.get("kms_driven", 50000)),
        "Fuel_Type": fuel_mapping.get(payload.get("fuel_type", "Petrol"), 0),
        "Seller_Type": seller_mapping.get(payload.get("seller_type", "Dealer"), 0),
        "Transmission": transmission_mapping.get(payload.get("transmission", "Manual"), 0),
        "Owner": int(payload.get("owner", 1)),
    }])

    predicted_price = MODEL.predict(input_data)[0]
    return float(predicted_price)


def app(environ, start_response):
    method = environ.get("REQUEST_METHOD", "GET")
    path = environ.get("PATH_INFO", "/")

    if method == "POST" and path == "/predict":
        try:
            content_length = int(environ.get("CONTENT_LENGTH", 0))
            body = environ["wsgi.input"].read(content_length).decode("utf-8") if content_length else ""
            payload = parse_qs(body)
            data = {key: values[0] for key, values in payload.items()}
            price = predict_price(data)
            response_body = json.dumps({"predicted_price": price}).encode("utf-8")
            start_response("200 OK", [("Content-Type", "application/json"), ("Content-Length", str(len(response_body)))])
            return [response_body]
        except Exception as exc:
            response_body = json.dumps({"error": str(exc)}).encode("utf-8")
            start_response("500 Internal Server Error", [("Content-Type", "application/json"), ("Content-Length", str(len(response_body)))])
            return [response_body]

    message = ""
    if method == "GET" and path == "/":
        response_body = build_html(message).encode("utf-8")
        start_response("200 OK", [("Content-Type", "text/html; charset=utf-8"), ("Content-Length", str(len(response_body)))])
        return [response_body]

    response_body = build_html("<p>Not found.</p>").encode("utf-8")
    start_response("404 Not Found", [("Content-Type", "text/html; charset=utf-8"), ("Content-Length", str(len(response_body)))])
    return [response_body]


if __name__ == "__main__":
    from wsgiref.simple_server import make_server

    server = make_server("0.0.0.0", 8000, app)
    print("Serving on http://localhost:8000")
    server.serve_forever()
