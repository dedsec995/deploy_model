import joblib
from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel

# 1. Define the input data format using Pydantic
class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

# Global dictionary to store the loaded model
ml_models = {}

# 2. Setup Lifespan to load the model on startup
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model into memory
    payload = joblib.load("model.joblib")
    ml_models["iris_classifier"] = payload["model"]
    ml_models["target_names"] = payload["targets"]
    yield
    # Clean up on shutdown
    ml_models.clear()

app = FastAPI(lifespan=lifespan)

# 3. Define the Inference Endpoint
@app.post("/predict")
async def predict(data: IrisInput):
    # Prepare data for model
    features = [[
        data.sepal_length, 
        data.sepal_width, 
        data.petal_length, 
        data.petal_width
    ]]
    
    # Run Inference
    model = ml_models["iris_classifier"]
    prediction = model.predict(features)[0]
    label = ml_models["target_names"][prediction]
    
    return {
        "prediction_index": int(prediction),
        "label": label
    }

@app.get("/")
def home():
    return {"message": "ML Inference API is running. Go to /docs for testing."}