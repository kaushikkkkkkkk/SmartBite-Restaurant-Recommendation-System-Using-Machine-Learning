import pandas as pd
import numpy as np
import random
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

#Loading data
orders = pd.read_csv("orders.csv")
vendors = pd.read_csv("vendors.csv").rename(columns={"id": "vendor_id"})
locations = pd.read_csv("train_locations.csv").rename(columns={"location_number": "LOC_NUM", "customer_id": "CID"})

#Preparing positive samples
orders = orders.rename(columns={"customer_id": "CID", "vendor_id": "vendor_id"})
orders = orders[["CID", "LOCATION_NUMBER", "vendor_id"]].dropna()
orders = orders.rename(columns={"LOCATION_NUMBER": "LOC_NUM"})
orders["target"] = 1

#Merging vendor and location info
orders = pd.merge(orders, vendors, on="vendor_id", how="left")
orders = pd.merge(orders, locations, on=["CID", "LOC_NUM"], how="left")

#Adding negative samples
print(" Adding few negative samples...")

unique_customers = orders["CID"].unique()
all_vendors = vendors["vendor_id"].unique()
negatives = []

for cid in random.sample(list(unique_customers), 500):  # limit to 500 customers
    loc_nums = orders[orders["CID"] == cid]["LOC_NUM"].unique()
    ordered = orders[orders["CID"] == cid]["vendor_id"].unique()
    non_ordered = list(set(all_vendors) - set(ordered))

    for loc in loc_nums:
        sampled = random.sample(non_ordered, min(3, len(non_ordered)))  # 3 negatives
        for v in sampled:
            negatives.append([cid, loc, v, 0])

neg_df = pd.DataFrame(negatives, columns=["CID", "LOC_NUM", "vendor_id", "target"])
neg_df = pd.merge(neg_df, vendors, on="vendor_id", how="left")
neg_df = pd.merge(neg_df, locations, on=["CID", "LOC_NUM"], how="left")

#Combining positives and negatives
training_df = pd.concat([orders, neg_df], ignore_index=True)

#Training model
features = [
    "delivery_charge",
    "serving_distance",
    "is_open",
    "latitude_x",       # vendor latitude
    "longitude_x",      # vendor longitude
    "latitude_y",       # customer latitude
    "longitude_y"       # customer longitude
]

training_df = training_df.dropna(subset=features + ['target'])

X = training_df[features]
y = training_df["target"]

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

#EvaluationMOdel
y_pred = clf.predict(X_val)
print("\n Classification Report:")
print(classification_report(y_val, y_pred))

#Prediction for test set
print("\n Generating predictions for test customers...")

test_customers = pd.read_csv("test_customers.csv")
test_locations = pd.read_csv("test_locations.csv").rename(columns={"location_number": "LOC_NUM"})
test_locations["CID"] = test_locations["customer_id"]

#Cartesian join between test locations and all vendors
test_pairs = test_locations.assign(key=1).merge(vendors.assign(key=1), on="key").drop("key", axis=1)

#Filter and prediction
test_pairs = test_pairs.dropna(subset=features)
X_test = test_pairs[features]
test_pairs["score"] = clf.predict_proba(X_test)[:, 1]

#Obtaining best vendor per (CID, LOC_NUM)
top_vendors = (
    test_pairs.loc[test_pairs.groupby(["CID", "LOC_NUM"])["score"].idxmax()]
    [["CID", "LOC_NUM", "vendor_id"]]
)

#Format for submission
top_vendors["CID X LOC_NUM X VENDOR"] = (
    top_vendors["CID"] + " X " + top_vendors["LOC_NUM"].astype(str) + " X " + top_vendors["vendor_id"].astype(str)
)
top_vendors["target"] = 1
submission = top_vendors[["CID X LOC_NUM X VENDOR", "target"]]

#Saving of Output
submission.to_csv("submission.csv", index=False)
print("\n submission.csv generated successfully.")
