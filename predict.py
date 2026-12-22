import pandas as pd
import joblib

saved = joblib.load("deliveries_model.joblib")

model = saved["model"]
features = saved["features"]
threshold = saved["threshold"]

new_delivery = pd.DataFrame(
    [[35, 4, 17, 7.5, 3, 450, 80]],
    columns=features
)

prediction = model.predict_proba(new_delivery)



probability = prediction[0, 1]
print(f"вероястность опаздания:  {probability:.2%}")
print(f"порог предупреждения: {threshold:.2%}")

if probability >= threshold:
    print("Решение: предупредить клиента")
else:
    print("Решение: не предупреждать клиента")