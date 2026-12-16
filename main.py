from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import numpy as np

app = FastAPI(title='House Price Prediction')

@app.get("/")
def home():
    return {'Welcome to House Price Prediction API'}

model = joblib.load('housing_model.joblib')

class HouseFeatures(BaseModel):
    MedInc: float = Field(gt=0)
    HouseAge: float = Field(gt=0)
    AveRooms: float = Field(gt=0)
    AveBedrms: float = Field(gt=0)
    Population: float = Field(gt=0)
    AveOccup: float = Field(gt=0)
    Latitude: float = Field(ge=32, le=42)
    Longitude: float = Field(ge=-125, le=-114)


@app.post("/predict")

def predict_price(data : HouseFeatures):
    input_data = np.array([[
        data.MedInc, 
        data.HouseAge, 
        data.AveRooms, 
        data.AveBedrms, 
        data.Population, 
        data. AveOccup, 
        data.Latitude, 
        data.Longitude]])
    prediction = model.predict(input_data)

    return {'Predicted_price' : prediction[0]}




