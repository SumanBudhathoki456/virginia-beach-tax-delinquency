# Virginia Beach Real Estate Tax Delinquency Analysis

An exploratory data analysis and predictive modeling project examining real estate tax delinquency patterns in Virginia Beach, Virginia, using publicly available city datasets.

**Author:** Suman Budhathoki  
**Portfolio:** https://sumanbudhathoki456.github.io/

## Project overview

This project explores the scale, distribution, and potential drivers of delinquent real estate taxes in Virginia Beach. It combines descriptive analysis, visualizations, address-based occupancy classification, concentration analysis, and a Random Forest regression model.

## Research questions

- How large is the outstanding real estate tax balance?
- How does delinquency vary across districts, neighborhoods, and ZIP codes?
- How is delinquent debt distributed across properties?
- Do property value and estimated owner-occupancy status relate to delinquent amounts?
- How well can property characteristics predict the total delinquent amount?

## Data sources

The notebook loads the datasets directly from the City of Virginia Beach Open Data portal. The secondary dataset URL below was corrected to the working link supplied for this project:

1. **Delinquent Real Estate Taxes**  
   https://data.virginiabeach.gov/datasets/1b2d03addfaa41bb83c17f9237e1504c_0.csv

2. **Property dataset (used as the secondary property/sales source in the notebook)**  
   https://data.virginiabeach.gov/datasets/948bc15e637c4bd6a65fb94ae633e052_0.csv

The notebook uses a left join on `GPIN` to retain delinquent-tax records even when a matching property-sales record is unavailable. Sales-related fields can therefore be missing for some records. Confirm the number of matched GPINs before interpreting analyses that depend on sales data.

### Delinquent-tax dataset scope and metadata

The **Delinquent Real Estate Taxes** dataset is published by the City Treasurer's Office of the City of Virginia Beach and distributed through the City's open-data portal (`data.vbgov.com`). It contains information about delinquent real estate taxes; bills that are not past due are not included. The source metadata states that the dataset is updated **daily**. The public availability of the data does not imply that every record is complete, current, or independently verified.

The source metadata describes these principal attributes:

| Field | Description |
|---|---|
| Owner Name | Primary owner of the parcel; additional owners may not be listed. |
| Mail Address | Primary owner's current mailing address. |
| City/State/Zip | City, state, and ZIP code for the mailing address. |
| GPIN | Geographic Parcel Identification Number. |
| Situs Address | Physical location of the parcel; may be blank for vacant land. |
| Property Description | Legal property description. |
| District | One of the 10 City of Virginia Beach districts. |
| Tax Year | Tax year in which the real estate taxes were levied and due. |
| Bill Number / Installment | Identifiers for the delinquent bill and installment. |
| Tax Due | Tax amount due for the bill and installment. |
| Penalty Due | Penalty amount due. |
| Interest Due | Interest amount due as of the data-extract date. |
| Fee Due | Fee amount due. |
| Total Delinquent Amount Due | Total of tax, penalty, interest, and fees for the bill and installment. |

**Source contact (as listed in the dataset metadata):** City Treasurer's Office, Deputy Treasurer for Real Estate; `vbre4you@vbgov.com`; 757-385-8258.

### Dataset-specific notes and disclaimer coverage

**Dataset 1 — Delinquent Real Estate Taxes:** The City Treasurer's Office is identified as the source. The dataset metadata describes the delinquency scope, daily update frequency, and the fields listed above. The City of Virginia Beach disclaimer below applies to this City-supplied dataset.

**Dataset 2 — Property dataset:** This file is also linked from the City of Virginia Beach Open Data portal and is used as the secondary property/sales source in the notebook. The project materials do not include a separate, dataset-specific disclaimer or complete metadata record for this file. Accordingly, this README does not invent additional terms or claim that a separate property-dataset disclaimer was published. The City's general disclaimer below is included for the City-supplied data used by this project. Review the current source-page metadata and terms for this second dataset before redistribution or reuse.

The two datasets are separate sources and may have different fields, update schedules, coverage, and limitations. The project does not assume that every delinquent-tax record has a matching property record; verify GPIN overlap and missing values before drawing conclusions from merged fields.

### City of Virginia Beach source disclaimer

The City of Virginia Beach's dataset use terms request that applications using data supplied by the City include the following disclaimer. This project reproduces it here:

> The data made available here has been modified for use from its original source, which is the City of Virginia Beach. Neither the City of Virginia Beach nor the Office of the Chief Information Officer (CIO) makes any claims as to the completeness, timeliness, accuracy or content of any data contained in this application; makes any representation of any kind, including, but not limited to, warranty of the accuracy or fitness for a particular use; nor are any such warranties to be implied or inferred with respect to the information or data furnished herein. The data is subject to change as modifications and updates are complete. It is understood that the information contained in the web feed is being used at one's own risk.

Review the City's current [Terms of Use](https://data.virginiabeach.gov/) and the metadata pages for **both** datasets before reusing or redistributing either file, as source terms and metadata may change.

**Privacy note:** The source data may contain property-owner names and street addresses. This repository does not include a separate raw-data export. The committed notebook has saved cell outputs cleared to avoid publishing row-level records. If you run the notebook again, review and clear outputs before committing or sharing it.

## Tools and libraries

- Python
- pandas and NumPy
- Matplotlib and Seaborn
- scikit-learn
- fuzzywuzzy and python-Levenshtein
- Jupyter Notebook / Google Colab

## Analysis workflow

1. Load the City of Virginia Beach datasets.
2. Inspect columns, data types, missing values, and duplicates.
3. Clean fields and prepare the GPIN join key.
4. Merge delinquent-tax and property-sales records.
5. Summarize delinquency by district and visualize distributions.
6. Explore relationships between property sale price and delinquent amounts.
7. Compare estimated owner-occupied and non-owner-occupied records using fuzzy address matching.
8. Examine neighborhood and ZIP-code summaries.
9. Use a Lorenz curve / Pareto-style calculation to assess debt concentration.
10. Prepare features and train/evaluate a Random Forest regression model.

## Selected findings recorded in the notebook

These are the results documented in the notebook's analysis section and saved model output. Treat them as a snapshot of that notebook run, not as current citywide statistics:

- 2,912 unique delinquent parcels were reported.
- Total tax due was reported as **$13,280,662.83**; median tax due was **$617.12**.
- The top 20% of delinquent properties were reported to account for **54.69%** of total debt.
- The notebook reports higher average delinquent amounts for records classified as non-owner-occupied than for owner-occupied records.
- Recorded Random Forest test metrics were **R² = 0.98**, **RMSE = $476.89**, and **MAE = $150.80**.
- `Total_Value` and `Improvement_Value` were the two most important features in the recorded model output.

## Important modeling limitations

The recorded R² is unusually high and needs further validation before being presented as evidence of reliable predictive performance.

- The train/test split is random at the row level. If the same GPIN appears in multiple tax-year or installment records, records for one property may appear in both training and test sets, inflating performance. Consider splitting by GPIN (grouped holdout) and/or by time.
- Median imputation and scaling are performed before the train/test split in the current notebook. Fit preprocessing only on training data using a scikit-learn pipeline to avoid data leakage.
- The owner-occupancy variable is an estimate based on fuzzy matching of mailing and situs addresses; it is not a verified ownership/occupancy classification.
- The socioeconomic ZIP-code labels and debt figures in the notebook's manually constructed `zip_data` section are entered directly in code. They are not calculated from an independently joined socioeconomic dataset and should be labeled illustrative unless independently verified.
- The project objective mentions GIS/spatial analysis, but the notebook primarily presents district, neighborhood, and ZIP-code summaries rather than a parcel-level GIS map.
- Check actual GPIN matches and missing `Sale_Price` values before interpreting sale-price analyses.

## How to run

### Option 1: Google Colab

1. Open the notebook in GitHub or upload it to Google Colab.
2. Run the cells from top to bottom.
3. The notebook reads the public CSV files from the URLs above, so internet access is required.

### Option 2: Local Jupyter environment

```bash
git clone https://github.com/YOUR-USERNAME/virginia-beach-tax-delinquency.git
cd virginia-beach-tax-delinquency

python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook
```

Open `virginia_beach_tax_delinquency.ipynb` and run the cells.

## Repository structure

```text
virginia-beach-tax-delinquency/
├── README.md
├── requirements.txt
├── .gitignore
└── virginia_beach_tax_delinquency.ipynb
```

## Presentation

- **Slides:** https://docs.google.com/presentation/d/1BND7BAycOHgC7_HHpYp4qJH-6e6DrmVP/edit?usp=drive_link
- **Presentation video:** https://youtu.be/mXkdEoK00xI

## Future improvements

- Rebuild preprocessing and modeling with a scikit-learn `Pipeline`.
- Use a group-aware split by GPIN and report cross-validation results.
- Compare baseline models with Random Forest and tune hyperparameters using cross-validation.
- Validate ZIP-code socioeconomic labels against authoritative Census or city data.
- Add a parcel-level map only after confirming reliable geographic coordinates and join keys.
- Add a data dictionary and a concise dashboard of validated findings.
