Got you — here is a **super simple, bash-only README** (short, clean, professor-friendly).

Copy/paste into `README.md`:

---

# **MLflow Lab — Quick Bash Instructions**

## **1. Create & Activate Environment**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## **2. Install Dependencies**

```bash
pip install -r requirements.txt
# or
pip install mlflow scikit-learn pandas numpy
```

## **3. Train & Log the Model**

```bash
python3 random_forest.py
```

This logs the model under:

```
mlruns/0/models/<model_id>/artifacts/
```

![alt text](screenshots/terminal_output.png)

## **4. Start MLflow UI**

```bash
mlflow ui
```

Open:

```
http://127.0.0.1:5000
```
![alt text](screenshots/Mlflow_ui.png)


## **5. Serve the Logged Model**

(Replace with your model ID)

```bash
mlflow models serve \
  --env-manager=local \
  -m mlruns/0/models/m-bd10dcd4432d426d9847156a286bc379/artifacts \
  -p 5001
```

Server runs at:

```
http://127.0.0.1:5001
```

(404 on `/` is normal.)

## **6. Send Prediction Request**

```bash
python3 - <<EOF
import requests

url = "http://127.0.0.1:5001/invocations"

payload = {
    "dataframe_records": [{
        "MedInc": 8.3252,
        "HouseAge": 41,
        "AveRooms": 6.98,
        "AveBedrms": 1.02,
        "Population": 322,
        "AveOccup": 2.55,
        "Latitude": 37.88,
        "Longitude": -122.23
    }]
}

print(requests.post(url, json=payload).json())
EOF
```

Expected:

```
{'predictions': [4.x]}
```

![alt text](screenshots/terminal_output.png)

## **7. Screenshots**

Additional screenshots are in the screenshots folder


