# TrueCTC --- Indian Tech Market Value Estimator

An end-to-end machine learning project that estimates technology-role
compensation in the Indian job market using job-posting data,
skill-based features, company compensation tiers, and experience-aware
calibration. The project includes a data collection and preparation
workflow, an XGBoost regression model, and an interactive Streamlit
application with skill-upgrade simulations.

```{=html}
<p align="center">
```
`<img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">`{=html}
`<img src="https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">`{=html}
`<img src="https://img.shields.io/badge/Model-XGBoost-EB5424?logo=xgboost&logoColor=white" alt="XGBoost">`{=html}
`<img src="https://img.shields.io/badge/Status-Project-blue" alt="Project status">`{=html}
```{=html}
</p>
```
> **Live demo:** Add your Streamlit Community Cloud URL here after
> deployment.

------------------------------------------------------------------------

## Table of contents

-   [Overview](#overview)
-   [Key features](#key-features)
-   [How the system works](#how-the-system-works)
-   [Data pipeline](#data-pipeline)
-   [Feature engineering and model](#feature-engineering-and-model)
-   [Model performance](#model-performance)
-   [Compensation calibration](#compensation-calibration)
-   [Skill-upgrade simulator](#skill-upgrade-simulator)
-   [Tech stack](#tech-stack)
-   [Repository structure](#repository-structure)
-   [Run locally](#run-locally)
-   [Docker](#docker)
-   [Limitations](#limitations)
-   [Future improvements](#future-improvements)
-   [Disclaimer and data attribution](#disclaimer-and-data-attribution)

------------------------------------------------------------------------

## Overview

Compensation in India's technology job market varies with several
factors, including professional experience, employer type, technical
skills, and (particularly for early-career candidates) educational
background.

A simple salary average cannot represent all of these differences.
TrueCTC approaches the problem as a supervised regression task and
combines a trained model with additional calibration logic.

The workflow documented in this repository processes job-posting data
collected from Naukri.com. The project documentation and notebooks
describe a corpus of more than 3,300 salary-disclosed listings,
collected from approximately 1,600 search-result pages.

### What the project aims to address

-   **Employer-tier differences:** similar skills may be associated with
    different compensation levels across product companies, consulting
    firms, and IT services companies.
-   **Skill combinations:** candidates typically have a portfolio of
    skills rather than one isolated skill.
-   **Career stage:** educational background can matter more at the
    beginning of a career and less as professional experience grows.
-   **Actionable skill insights:** users can explore how adding a skill
    changes the model's estimated compensation.

## Key features

-   Estimates a compensation value from candidate and role-related
    inputs.
-   Uses an XGBoost regression model trained on engineered job-posting
    data.
-   Normalizes skill names and maps roles into technology domains.
-   Uses company compensation tiers as a model feature.
-   Applies experience-aware calibration for college tier and academic
    branch.
-   Includes a what-if skill simulator that compares predictions before
    and after adding a skill.
-   Provides four Jupyter notebooks documenting collection, extraction,
    cleaning, feature engineering, and model training.

## How the system works

``` mermaid
flowchart TD
    A[Public job postings] --> B[Job-link collection]
    B --> C[Job-detail extraction]
    C --> D[Cleaning and validation]
    D --> E[Skill normalization and role mapping]
    E --> F[Feature engineering]
    F --> G[XGBoost model training]
    G --> H[Saved model]
    H --> I[Streamlit application]
    J[Skill compensation lookup] --> I
    K[Domain-to-skill mapping] --> I
    I --> L[Base compensation estimate]
    L --> M[Experience and education calibration]
    M --> N[Estimated CTC range]
    I --> O[What-if skill comparison]
```

## Data pipeline

The workflow is split across four notebooks in
[`Data_prep_Notebooks/`](./Data_prep_Notebooks/).

### 1. Collect job-card links

**Notebook:** `Step1_get_valid_jobcard_links.ipynb`

-   Traverses search-result pages across technology-related job
    categories.
-   Uses Selenium and BeautifulSoup to inspect dynamically rendered job
    cards.
-   Filters for listings with disclosed salary information.
-   Deduplicates collected job URLs.

The original README records approximately 1,599 search pages and 3,314
unique job URLs for this collection run.

### 2. Extract job details

**Notebook:** `Step2_get_job_details_from_links.ipynb`

Extracts structured information from job listings, including:

-   Job title
-   Company
-   Disclosed salary
-   Required experience
-   Location
-   Tagged skills

The notebook documents incremental data writing to support recovery if
extraction is interrupted.

### 3. Clean data and engineer features

**Notebook:** `Step3_eda_Feature_enginerring_extraction.ipynb`

The documented preparation workflow includes:

-   Parsing salary ranges into LPA values.
-   Converting experience ranges into years.
-   Canonicalizing skill-name variations.
-   Filtering infrequent skills.
-   Categorizing companies into three compensation tiers.
-   Mapping job titles into seven broad technology domains.
-   Expanding salary and experience ranges into lower-bound and
    upper-bound training observations.

The seven role domains documented in the workflow are:

1.  `Data_Ai_and_Analytics`
2.  `Software_Engineering_and_QA`
3.  `Cloud_Devops_Security`
4.  `Erp_Crm_and_Enterprise`
5.  `UI_UX_and_Design`
6.  `It_Infrastructure_And_Network`
7.  `Others`

### 4. Encode skills and train the model

**Notebook:** `Step4_make_model.ipynb`

This notebook documents the skill-based feature construction, train/test
split, hyperparameter search, and XGBoost model training.

## Feature engineering and model

### Skill-based compensation features

Instead of creating a large sparse one-hot feature for every skill, the
pipeline uses per-skill median compensation values, segmented by company
tier.

For the selected skills, the workflow calculates:

-   **`skill_salary_avg`:** a quadratic-weighted average of the
    highest-valued skill compensation signals (up to four).
-   **`best_skill_salary`:** the highest individual skill compensation
    signal.

For the top (m = `\min`{=tex}(4,k)) skill values ordered from highest to
lowest:

\[ S\_{`\mathrm{avg}`{=tex}} = `\frac{\sum_{i=1}^{m} S_{(i)}^2}`{=tex}
{`\sum`{=tex}*{i=1}\^{m} S*{(i)}} \]

\[ S\_{`\mathrm{best}`{=tex}} = `\max`{=tex}(S_1,S_2,`\ldots`{=tex},S_k)
\]

Here, (S_i) is the median compensation value associated with a skill for
the selected company tier.

### Training and validation approach

The documented training workflow uses:

-   **Estimator:** XGBoost Regressor
-   **Hyperparameter tuning:** GridSearchCV with three-fold
    cross-validation
-   **Data splitting:** GroupShuffleSplit grouped by job ID

Grouping by job ID is intended to keep the two augmented observations
derived from the same original job listing together in either the
training or test split, reducing augmentation leakage.

The notebook documents the following model configuration:

``` python
XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=3,
    subsample=1.0,
    colsample_bytree=0.6,
    enable_categorical=True,
    random_state=42
)
```

## Model performance

The supplied project documentation reports the following regression
results:

  Dataset split     Mean Absolute Error (MAE)   R² score
  --------------- --------------------------- ----------
  Training                         ₹2.705 LPA      0.900
  Held-out test                    ₹2.900 LPA      0.877

The reported feature importances are:

  Feature                 Importance
  --------------------- ------------
  `experience`                 35.2%
  `company_tier`               31.7%
  `skill_salary_avg`           18.3%
  `best_skill_salary`          13.8%
  `job_role`                    1.1%

These figures are the metrics recorded in the project's current
documentation. They should be interpreted in the context of the
collected listings, feature definitions, and validation split---not as a
guarantee of an individual's offer or market salary.

## Compensation calibration

The project applies post-processing to the model output to account for
educational background and career stage.

### Fresher / student calibration

The original methodology documents college-tier weights and branch
weights, then combines them into a raw multiplier:

\[ M\_{`\mathrm{raw}`{=tex}} = W\_{`\mathrm{tier}`{=tex}}
`\times `{=tex}W\_{`\mathrm{branch}`{=tex}} \]

The effective multiplier is designed to move toward 1 as professional
experience increases:

\[ M\_{`\mathrm{effective}`{=tex}} = 1 + (M\_{`\mathrm{raw}`{=tex}} - 1)
e\^{-0.3`\max`{=tex}(0,`\mathrm{Experience}`{=tex}-2)} \]

### Experienced-professional calibration

For experienced candidates, the documented college-tier adjustment
decays exponentially with experience:

\[ M\_{`\mathrm{effective}`{=tex}} = 1 + (W\_{`\mathrm{tier}`{=tex}} -
1)e\^{-0.3`\mathrm{Experience}`{=tex}} \]

The final estimate is calculated as:

\[ `\mathrm{Final\ CTC}`{=tex} =
`\mathrm{Model\ Prediction}`{=tex}`\times `{=tex}M\_{`\mathrm{effective}`{=tex}}
\]

These multipliers are analytical assumptions used by this project; they
are not universal industry standards.

## Skill-upgrade simulator

The Streamlit application includes a what-if comparison for skills.

For each eligible skill not already selected, the app can compare the
baseline prediction with a prediction after adding that skill:

\[ `\Delta `{=tex}`\mathrm{CTC}`{=tex}\_s =
`\mathrm{Predict}`{=tex}(`\mathrm{Skills}`{=tex}`\cup`{=tex}{s}) -
`\mathrm{Predict}`{=tex}(`\mathrm{Skills}`{=tex}) \]

The application can then show the top three positive estimated changes
as potential skill-upgrade suggestions.

A positive modelled change is not a promise that learning a skill will
produce the same increase in a real job offer. It is a model-based
comparison under the selected inputs.

## Tech stack

  Area                         Tools
  ---------------------------- -----------------------------------
  Language                     Python
  Data collection              Selenium, BeautifulSoup, Requests
  Data processing              Pandas, NumPy
  Storage / querying           SQLite
  Machine learning             XGBoost, scikit-learn
  Model serialization          Joblib / pickle
  Analysis and visualization   Matplotlib, Seaborn, Plotly, SHAP
  Application                  Streamlit
  Environment / dependencies   `venv`, pip, uv
  Containerization             Docker

## Repository structure

``` text
truectc-indian-tech-market-value-estimator/
├── Data_prep_Notebooks/
│   ├── Step1_get_valid_jobcard_links.ipynb
│   ├── Step2_get_job_details_from_links.ipynb
│   ├── Step3_eda_Feature_enginerring_extraction.ipynb
│   └── Step4_make_model.ipynb
├── app.py
├── salary_engi_way2.pkl
├── record.json
├── domain_mapping.json
├── requirements.txt
├── pyproject.toml
├── uv.lock
├── Dockerfile
├── .dockerignore
├── .gitignore
└── README.md
```

The notebooks describe intermediate collection and processing outputs.
Those generated files are not shown in the repository tree above unless
they are committed to the repository.

## Run locally

### 1. Clone the repository

``` bash
git clone https://github.com/deepeshkumar81311/truectc-indian-tech-market-value-estimator.git
cd truectc-indian-tech-market-value-estimator
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

``` powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

``` bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Start the application

``` bash
python -m streamlit run app.py
```

Open the local URL printed in the terminal (normally
`http://localhost:8501`).

> Ensure that `salary_engi_way2.pkl`, `record.json`, and
> `domain_mapping.json` remain in the project root. The application uses
> these files at runtime.

## Docker

A `Dockerfile` is included for container-based execution.

``` bash
docker build -t truectc .
docker run -p 8501:8501 truectc
```

Then open `http://localhost:8501`.

## Limitations

-   The model learns from salary information disclosed in the collected
    job postings; undisclosed listings are not represented in the same
    way.
-   Job-posting compensation is not identical to an accepted offer,
    total rewards, or campus placement outcome.
-   Coverage and sample sizes can vary by role, skill, employer,
    location, and time.
-   Company tiers, skill-value lookups, and educational-background
    multipliers are project-specific engineered assumptions.
-   The skill simulator measures changes in model output, not causal
    salary gains from learning a skill.
-   Predictions should be treated as estimates for exploration, not as
    salary guarantees or financial/career promises.

## Future improvements

-   Refresh the job-posting dataset periodically and track changes over
    time.
-   Expand coverage across locations, job families, and employer
    categories.
-   Add stronger temporal and geographic validation.
-   Compare additional regression models and calibration strategies.
-   Add model explainability and prediction-uncertainty information to
    the application.
-   Automate data-quality checks and model retraining.
-   Publish a documented live deployment link and application
    screenshots.

## Disclaimer and data attribution

This project is an educational and portfolio-oriented machine learning
application. Job-listing information is attributed to Naukri.com, the
source referenced by the collection notebooks. This repository does not
claim affiliation with or endorsement by Naukri.com.

Collection and reuse of website data must comply with the source
website's terms, applicable law, and any access restrictions. The
estimates produced by TrueCTC are informational only and should not be
treated as guaranteed compensation, recruitment advice, or an offer from
an employer.
