import pandas as pd
from sklearn.model_selection import train_test_split
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

FN_COST = 5000
FP_COST = 300
MAX_DEPTH = 10
N_ESTIMATORS = 100
THRESHOLD = 0.20
ALL_FEATURES = [
    "distance_km",
    "stops_count",
    "departure_hour",
    "traffic_score",
    "rain_forecast_mm",
    "cargo_weight_kg",
    "time_budget_min"
]

MODEL_FEATURES = [
    "distance_km",
    "stops_count",
    "departure_hour",
    "traffic_score",
    "cargo_weight_kg",
    "time_budget_min"
]

def load_data(file_path):
    df = pd.read_csv(file_path)
    df = df.dropna(subset=ALL_FEATURES)

    df["late"] =  (df["delivery_status"] == "late").astype(int)

    X = df[ALL_FEATURES]
    y = df["late"]
    return X, y


def train_model(X_train, y_train):
    model = RandomForestClassifier(
        max_depth=MAX_DEPTH,
        random_state=22,
        n_estimators=N_ESTIMATORS
    )

    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= THRESHOLD).astype(int)

    matrix = confusion_matrix(y_test, predictions)

    tn, fp, fn, tp = matrix.ravel()

    print("tn: ", tn, " fp: ", fp, " fn: ", fn, " tp: ", tp)
    print("потеря при модели: ", fp*FP_COST + fn*FN_COST)

    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    fpr = fp / (fp + tn)
    f1 = 2*(precision * recall)/(precision + recall)

    print("Модель ","Accuracy: ", accuracy, " Precision: ", precision, " Recall: ", recall, " fpr: ", fpr, " f1: ", f1)

    #Baseline
    sum_y_test = y_test.sum()   
    print("baseline 1 ", sum_y_test*FN_COST)                  
    print()
    print("baseline 2 ", (len(y_test) - sum_y_test)*FP_COST)  

def save_model(model, file_path):
    joblib.dump(
        {"model": model, "features": MODEL_FEATURES, "threshold": THRESHOLD},
        file_path
    )
    print("модель сохранена")

def main():
    X, y = load_data("deliveries.csv")
    X_holdout, y_holdout = load_data("deliveries_holdout.csv")
    X_holdout = X_holdout[MODEL_FEATURES]

    X_train, _, y_train, _ = train_test_split(
        X, y,
        test_size=0.2,
        random_state=24,
        stratify=y
    )

    X_train = X_train[MODEL_FEATURES]
    model = train_model(X_train, y_train)

    evaluate_model(model, X_holdout, y_holdout)

    save_model(model, "deliveries_model.joblib")

if __name__ == "__main__":
    main()