import pandas as pd
import numpy as np
import csv

def bayesian_advanced_analysis(csv_file_path):
    df = pd.read_csv(csv_file_path)
    
    zero_day_clean = df['Zero-Day?'].astype(str).str.strip().str.lower()
    df['is_zero_day'] = np.where(zero_day_clean == 'yes', 1, 0)
    
    df['cumulative_successes'] = df['is_zero_day'].cumsum()
    df['cumulative_trials'] = np.arange(1, len(df) + 1)
    
    df['Running_Alpha'] = 1 + df['cumulative_successes']
    df['Running_Beta'] = 1 + (df['cumulative_trials'] - df['cumulative_successes'])
    
    df['Posterior_P(Zero-Day)'] = df['Running_Alpha'] / (df['Running_Alpha'] + df['Running_Beta'])
    
    pdf_data = df.groupby('vulnerabilityType')['is_zero_day'].agg(['sum', 'count']).reset_index()
    pdf_data.rename(columns={'sum': 'Total_Zero_Days', 'count': 'Total_Observed'}, inplace=True)
    
    pdf_data['PDF_Alpha'] = 1 + pdf_data['Total_Zero_Days']
    pdf_data['PDF_Beta'] = 1 + (pdf_data['Total_Observed'] - pdf_data['Total_Zero_Days'])
    
    pdf_data['Expected_Type_Prevalence'] = pdf_data['PDF_Alpha'] / (pdf_data['PDF_Alpha'] + pdf_data['PDF_Beta'])
    
    print("\n=== Posterior P(Zero-Day) Trend ===")
    print(df[['vendorProject', 'vulnerabilityType', 'Zero-Day?', 'Posterior_P(Zero-Day)']].to_string())
    
    final_prevalence = df['Posterior_P(Zero-Day)'].iloc[-1]
    print(f"\nFinal Overall Bayesian Prevalence: {final_prevalence:.2%}")
    
    print("\n=== PDF per Vuln Type ===")
    pdf_data_sorted = pdf_data.sort_values(by='Total_Observed', ascending=False)
    print(pdf_data_sorted[['vulnerabilityType', 'PDF_Alpha', 'PDF_Beta', 'Expected_Type_Prevalence']].to_string(index=False))

    return df, pdf_data

if __name__ == "__main__":
    main_dataset, pdf_summary = bayesian_advanced_analysis('three.csv')