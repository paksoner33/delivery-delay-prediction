from train import load_data, FP_COST, FN_COST, N_ESTIMATORS
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix 
import numpy as np


def find_best_model(X_train, y_train, cv):
    best_loss = float("inf")
    best_threshold = 0
    best_model_name = ""
    best_depth = 0

    for depth in range(2, 21):
        models = {
            "DecisionTree": DecisionTreeClassifier(
                max_depth=depth,
                random_state=22
            ),
            "RandomForest": RandomForestClassifier(
                max_depth=depth,
                random_state=22,
                n_estimators=N_ESTIMATORS
            )
        }

        for name, candidate in models.items():
            loss, threshold = find_best_threshold(candidate, X_train, y_train, cv)
            if loss < best_loss:
                best_threshold = threshold
                best_loss = loss
                best_model_name = name
                best_depth = depth
        
    return best_model_name, best_depth, best_threshold, best_loss


def compare_features(X_train, y_train, cv):
    for delete in [[], ["departure_hour"], ["rain_forecast_mm"], ["departure_hour", "rain_forecast_mm"]]:
        X_new = X_train.drop(columns=delete)
        name, depth, threshold, loss = find_best_model(X_new, y_train, cv)
        print(name, depth, threshold, loss, delete)


def find_best_threshold(model, X_train, y_train, cv):
    best_loss = float("inf")
    best_threshold = 0
    probabilities = cross_val_predict(
        model,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba"
    )[:, 1]

    for threshold in np.linspace(0, 1, 101):
        res = (probabilities >= threshold).astype(int)
        matrix = confusion_matrix(y_train, res)
        tn, fp, fn, tp = matrix.ravel() 
        loss = fp * FP_COST + fn * FN_COST
        if best_loss > loss:
            best_loss = loss
            best_threshold = threshold

    return best_loss, best_threshold


def main():
    X, y = load_data("deliveries.csv")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=24,
        stratify=y
    )
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=22
    )
    compare_features(X_train, y_train, cv)


if __name__ == "__main__":
    main()