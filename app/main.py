from fastapi import FastAPI, UploadFile, File
import pandas as pd
import joblib

from preprocessing.preprocess_FINAL import transform

app = FastAPI()

model = joblib.load("model/model_2_Kfold.pkl")


@app.post("/predict_file")
async def predict_file(file: UploadFile = File(...)):
    # Проверяем расширение
    if not file.filename.endswith(".csv"):
        return {"error": "Only CSV"}

    # Читаем CSV в DataFrame
    contents = await file.read()
    df_raw = pd.read_csv(pd.io.common.BytesIO(contents))

    # Применяем твой препроцессинг
    df_processed = transform(df_raw)

    if df_processed.shape[0] == 0:
        return {"error": "All rows were filtered out by preprocessing"}

    # Предсказания
    preds = model.predict(df_processed)

    # Возвращаем список
    return {"predictions": preds.tolist()}
