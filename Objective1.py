import csv
from string import printable
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules


file_path = r"C:\Users\wfh\Downloads\Dataset - Sheet1.csv"
data_sets = pd.read_csv(file_path)
print("\n")
print(data_sets)

waw = []
for index, row in data_sets.iterrows():
    vendor = str(row['vendorProject']).strip()
    vuln = str(row['vulnerabilityType']).strip()
    waw.append([vendor, vuln])

te = TransactionEncoder()
item = te.fit(waw).transform(waw)

df = pd.DataFrame(item, columns=te.columns_)
num_records = len(df)
print("\n number of records in dataframe", num_records)

frequent_itemsets = apriori(df, min_support=0.005, use_colnames=True, max_len=2)
print("\nfrequent itemsets\n", frequent_itemsets)

rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.0)  

print("\n--- Association Rules ---")
if not rules.empty:
    rules = rules.sort_values(by=['lift', 'confidence'], ascending=[False, False])
    
    for idx, row in rules.iterrows():
        antecedents = ', '.join(list(row['antecedents']))
        consequents = ', '.join(list(row['consequents']))
        print(f"Rule: {antecedents} -> {consequents}")
        print(f"Support: {row['support']:.4f}")
        print(f"Confidence: {row['confidence']:.4f}")
        print(f"Lift: {row['lift']:.4f}")
        print("-" * 40)
else:
    print("\nNo association rules found.")

print("\n--- Frequency of Each Relationship ---")
counts_df = data_sets.groupby(['vendorProject', 'vulnerabilityType']).size().reset_index(name='Frequency Count')
counts_df = counts_df.sort_values(by='Frequency Count', ascending=False)
print(counts_df.to_string(index=False))