from train import load_data, FEATURES
X, y = load_data("deliveries.csv")

print(X.shape, y.shape)
print(FEATURES)
# models = {
#     "Дерево": DecisionTreeClassifier(
#         max_depth=10,
#         random_state=22
#     ),
#     "Рандом лес": RandomForestClassifier(
#         max_depth=10,
#         random_state=22,
#         n_estimators=100
#     )
# }

# for name, candidate in models.items():
#     scores = cross_val_score(
#         candidate,
#         X_train,
#         y_train,
#         cv=cv,
#         scoring="accuracy"
#     )
#     print(name)
#     print(scores)
#     print(scores.mean())


#   "", "departure_hour", "rain_forecast_mm", 


# best_score = 0
# best_score_name = ""
# best_depth = 0
# best_delete = ""
# for delete in [[], ["departure_hour"], ["rain_forecast_mm"], ["departure_hour", "rain_forecast_mm"]]:
#     local_best_score = 0
#     local_best_score_name = ""
#     local_best_depth = 0
    


#     X_new = X_train.drop(columns=delete)

#     for depth in range(2, 21):
#         models = {
#             "Дерево": DecisionTreeClassifier(
#                 max_depth=depth,
#                 random_state=22
#             ),
#             "Рандом лес": RandomForestClassifier(
#                 max_depth=depth,
#                 random_state=22,
#                 n_estimators=100
#             )
#         }


#         for name, candidate in models.items():
#             scores = cross_val_score(
#                 candidate,
#                 X_new,
#                 y_train,
#                 cv=cv,
#                 scoring="accuracy"
#             )
#             scores_mean = scores.mean()
#             # print(name)
#             # print(scores)
#             # print(scores_mean)
#             # print(depth)
#             # print()
#             if best_score < scores_mean:
#                 best_score = scores_mean
#                 best_score_name = name
#                 best_depth = depth
#                 best_delete = delete

#             if local_best_score < scores_mean:
#                 local_best_score = scores_mean
#                 local_best_score_name = name
#                 local_best_depth = depth
#     print(delete, local_best_score, local_best_depth, local_best_score_name)

# print("лучший чел", best_score, best_score_name, best_depth, best_delete) #0.8658416372013287 Рандом лес 14

# seven = []
# five = []
# count = 0

# for rand in range(1, 11):
#     cv = StratifiedKFold(
#         n_splits=5,
#         shuffle=True,
#         random_state=rand
#     )
    
#     candidate = RandomForestClassifier(max_depth=14, random_state=22, n_estimators=100)
#     scores = cross_val_score(
#         candidate,
#         X_train,
#         y_train,
#         cv=cv,
#         scoring="accuracy"
#     )
#     print("Все признаки", scores, scores.mean())
#     seven.append(scores.mean())
#     X_new = X_train.drop(columns = ['departure_hour', 'rain_forecast_mm'])
#     candidate = RandomForestClassifier(max_depth=11, random_state=22, n_estimators=100)
#     scores = cross_val_score(
#         candidate,
#         X_new,
#         y_train,
#         cv=cv,
#         scoring="accuracy"
#     )
#     print("5 признаков", scores, scores.mean())    

#     five.append(scores.mean())

#     if five[-1] > seven[-1]:
#         count +=1

# five = pd.DataFrame(five)
# seven = pd.DataFrame(seven)


# print("Среднее при 5", five.mean())
# print("Среднее при 7", seven.mean())
# print("Сколько раз при 5 больше чем при 7", count)



# X_new = X_train.drop(columns=["departure_hour", "rain_forecast_mm"])

# from sklearn.model_selection import cross_val_predict

# modelA = RandomForestClassifier(
#         max_depth=14,
#         random_state=22,
#         n_estimators=100
#     )

# modelB = RandomForestClassifier(
#         max_depth=11,
#         random_state=22,
#         n_estimators=100
#     )

# predictionA = cross_val_predict(
#     modelA, 
#     X_train,
#     y_train,
#     cv=cv
# )

# predictionB = cross_val_predict(
#     modelB,
#     X_new,
#     y_train,
#     cv=cv
# )

# print(predictionA[0:11])

# print(predictionB[0:11])

# from sklearn.metrics import confusion_matrix 
# matrixA = confusion_matrix(y_train, predictionA)
# matrixB = confusion_matrix(y_train, predictionB)

# print(matrixA)
# print(matrixB)

# tnA, fpA, fnA, tpA = matrixA.ravel()

# tnB, fpB, fnB, tpB = matrixB.ravel()

# print("потеря при моделе A: ", fpA*300 + fnA*5000)

# print("потеря при моделе B: ", fpB*300 + fnB*5000)


# Accuracy_A = (tpA + tnA) / (tpA + tnA + fpA + fnA)
# Precision_A = tpA / (tpA + fpA)
# Recall_A = tpA / (tpA + fnA)
# fpr_A = fpA / (fpA + tnA)
# f1_A = 2*(Precision_A * Recall_A)/(Precision_A + Recall_A)

# print("Модель A ","Accuracy: ", Accuracy_A, " Precision: ", Precision_A, " Recall: ", Recall_A, " fpr: ", fpr_A, " f1: ", f1_A)

# Accuracy_B = (tpB + tnB) / (tpB + tnB + fpB + fnB)
# Precision_B = tpB / (tpB + fpB)
# Recall_B = tpB / (tpB + fnB)
# fpr_B = fpB / (fpB + tnB)
# f1_B = 2*(Precision_B * Recall_B)/(Precision_B + Recall_B)

# print("Модель B ","Accuracy: ", Accuracy_B, " Precision: ", Precision_B, " Recall: ", Recall_B, " fpr: ", fpr_B, " f1: ", f1_B)



# results = X_train.copy()
# results["actual"] = y_train
# results["predicted"] = predictionB

# results = results[results["actual"] != results["predicted"]]

# fp = results[results["actual"] == 0]
# fn = results[results["actual"] == 1]

# print(fp.head(3).to_string())
# print()
# print(fn.head(3).to_string())

# #Baseline
# sum_y_train = y_train.sum()   
# print(sum_y_train*5000)                  #3 780 000
# print()
# print((len(y_train) - sum_y_train)*300)  #231 600







# predictionA = cross_val_predict(
#     modelA, 
#     X_train,
#     y_train,
#     cv=cv,
#     method="predict_proba"
# )

# predictionB = cross_val_predict(
#     modelB,
#     X_new,
#     y_train,
#     cv=cv,
#     method="predict_proba"
# )

# predictionA = predictionA[:, -1]

# predictionB = predictionB[:, -1]

# best_loss_A = float("inf")
# best_loss_B = float("inf")

# best_threshold_A = 0
# best_threshold_B = 0

# from sklearn.metrics import confusion_matrix 

# for threshold in np.linspace(0, 1, 101):
#     resA = (predictionA >= threshold).astype(int)

#     resB = (predictionB >= threshold).astype(int)


#     matrixA = confusion_matrix(y_train, resA)
#     matrixB = confusion_matrix(y_train, resB)

#     # print(matrixA)
#     # print(matrixB)

#     tnA, fpA, fnA, tpA = matrixA.ravel()

#     tnB, fpB, fnB, tpB = matrixB.ravel()

#     loss_A = fpA*300 + fnA*5000
#     loss_B = fpB*300 + fnB*5000


    

#     if best_loss_A > loss_A:
#         best_loss_A = loss_A
#         best_threshold_A = threshold

#     if best_loss_B > loss_B:
#         best_loss_B = loss_B
#         best_threshold_B = threshold
# print(best_loss_A)
# print(best_loss_B)







# best_threshold_A = 0.16
# best_threshold_B = 0.15

# resA = (predictionA >= best_threshold_A)

# resB = (predictionB >= best_threshold_B)

# from sklearn.metrics import confusion_matrix 
# matrixA = confusion_matrix(y_train, resA)
# matrixB = confusion_matrix(y_train, resB)


# tnA, fpA, fnA, tpA = matrixA.ravel()

# tnB, fpB, fnB, tpB = matrixB.ravel()
# print("tn: ", tnA, " fp: ", fpA, " fn: ", fnA, " tp: ", tpA)
# print("потеря при моделе A: ", fpA*300 + fnA*5000)
# print()
# print("tn: ", tnB, " fp: ", fpB, " fn: ", fnB, " tp: ", tpB)
# print("потеря при моделе B: ", fpB*300 + fnB*5000)


# Accuracy_A = (tpA + tnA) / (tpA + tnA + fpA + fnA)
# Precision_A = tpA / (tpA + fpA)
# Recall_A = tpA / (tpA + fnA)
# fpr_A = fpA / (fpA + tnA)
# f1_A = 2*(Precision_A * Recall_A)/(Precision_A + Recall_A)

# print("Модель A ","Accuracy: ", Accuracy_A, " Precision: ", Precision_A, " Recall: ", Recall_A, " fpr: ", fpr_A, " f1: ", f1_A)

# Accuracy_B = (tpB + tnB) / (tpB + tnB + fpB + fnB)
# Precision_B = tpB / (tpB + fpB)
# Recall_B = tpB / (tpB + fnB)
# fpr_B = fpB / (fpB + tnB)
# f1_B = 2*(Precision_B * Recall_B)/(Precision_B + Recall_B)

# print("Модель B ","Accuracy: ", Accuracy_B, " Precision: ", Precision_B, " Recall: ", Recall_B, " fpr: ", fpr_B, " f1: ", f1_B)