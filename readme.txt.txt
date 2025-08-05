RESTAURANT RECOMMENDER SYSTEM.

--Objective--
A recommender system that predicts which restaurant a customer is most likely to order from based on three factors-
1) Historical Order Data
2) Restuarant Metadata(metadata includes latitutude/longitude,delivery charges,tags)
3) Customer location


--Files Used--

-orders.csv: Historical order data (Train).
-train_customers.csv: Customer metadata (not used in current model).
-train_locations.csv: Location info for each customer, with masked latitude/longitude
-vendors.csv: Vendor (restaurant) metadata including latitude/longitude , delivery charge, tags.

-test_customers.csv & test_locations.csv: Test set for prediction.
-Sample SubmissionSampleSubmission.csv: Format reference for submission.
-submission.csv: Final output file with predictions.



--STEPS FOLLOWED--

Step 1: a)Load & Clean Positive Samples Loaded orders.csv

        b) Extracted (CID, LOC_NUM, vendor_id) for all real orders

        c) Labeled all as target = 1



Step 2: a)Add Vendor & Location Features Merged with vendors.csv (using vendor_id)

        b)Merged with train_locations.csv (using CID and LOC_NUM)
 
         c)Features used:  delivery_charge, serving_distance, is_open

                           latitude_x, longitude_x (vendor)

                           latitude_y, longitude_y (customer)

Step 3: a)Negative Sample Creation To help the model distinguish between likely and unlikely vendors:

         b)Selected 500 random customers

For each customer-location pair, sampled up to 3 vendors they didn’t order from These were labeled as target = 0
Added vendor and location features to these rows

         c) Combined with positive samples into final training_df

         Total Negatives Added: Approx 1,500 rows

Step 4: a) Model Training Trained a RandomForestClassifier using:

        b) All positive samples

        c) All selected negative samples

        d) Used train_test_split() with 20% validation

        e) Evaluated with classification_report

Step 5: a) Test Prediction
        b) Performed Cartesian join between:Test customer-location pairs (test_locations.csv)

c) All vendors Scored each (customer, loc, vendor) pair using trained model

d) Selected highest scoring vendor for each test (CID, LOC_NUM) combination


Step 5: Final output generated submission.csv


Thank you,Have a nice day:)

***---- G.KAUSHIK ----***
***---- email- kaushikgaja2@gmail.com ----***
***---- Mobile- +91 7981545640 ---***


