# TechCTC: ML-Driven Tech Compensation Estimator & Skill Valuation Pipeline

An end-to-end machine learning and data engineering project that scrapes, cleans, models, and analyzes compensation benchmarks across the Indian tech industry. Built using real-world job postings from Naukri.com, an XGBoost regression model with domain-aware skill encoding, and mathematical decay calibration for campus-to-industry career progression.

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.60+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.3+-EB5424?logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Live Demo](https://img.shields.io/badge/Streamlit_App-Live_Demo-blue?logo=streamlit&logoColor=white)](https://truectc-salary-engine-zk67mm9tp9exiuvk2nfp3c.streamlit.app/)

---

## 📌 Project Overview

Tech compensation in the Indian job market exhibits high variance driven by multiple interacting factors: years of experience, hiring company tier (product vs. service vs. consulting), specific tech stacks, and academic pedigree (college tier & branch for early-career professionals).

Traditional salary calculators rely on simplistic static averages or broad surveys that fail to capture:
1. **Tier-specific skill premiums** (e.g., Python pays differently at an IT services firm vs. a Tier-1 product unicorn).
2. **High-dimensional skill sparsity** (traditional one-hot encoding fails on diverse tech skill combinations).
3. **Career-stage pedigree decay** (college tier and branch strongly influence entry-level compensation but fade exponentially as industry experience grows).

**TechCTC** solves these challenges through an end-to-end data pipeline:
- Scrapes and parses **3,300+ salary-disclosed tech listings** from Naukri.com across ~1,600 search pages.
- Canonicalizes 100+ raw skill variants and categorizes companies into 3 distinct compensation tiers.
- Employs a **quadratic-weighted skill-to-salary encoding** that compresses multi-skill portfolios into compact, economically meaningful features.
- Trains an **XGBoost regressor** achieving **$R^2 \approx 0.88$** and **MAE $\approx ₹2.90$ LPA** on held-out test data.
- Integrates analytical **exponential decay multipliers** to calibrate compensation for freshers and experienced candidates.
- Serves predictions and **marginal skill ROI simulations** via an interactive Streamlit application.

---

## 🏗️ System Architecture & Data Flow

```mermaid
flowchart TD
    subgraph Data_Collection ["Phase 1: Web Scraping & Ingestion"]
        A[Naukri.com Search Pages\n~1,600 Pages] -->|Selenium + BeautifulSoup| B[Filtered Job Card URLs\njob_links.txt ~3,314 Links]
        B -->|Selenium DOM Extraction| C[Raw Job Records\nfinal_market_data.jsonl]
        C -->|SQLite Storage| D[(dataset.db / job_cards)]
    end

    subgraph Data_Engineering ["Phase 2: Cleaning & Feature Engineering"]
        D --> E[Salary & Experience Parser]
        E --> F[Skill Normalization & Filtering\nSynonym Canonicalization]
        F --> G[Company Tier Classifier\nRate = Avg Salary / Avg Exp]
        G --> H[Job Role Mapping\n7 Domain Roles]
        H --> I[Salary Band Augmentation\nLow/Min & High/Max Pairs]
        I --> J[(final_dataset.db / model_ready_jobs)]
    end

    subgraph Modeling ["Phase 3: Skill Encoding & ML Training"]
        J --> K[Per-Skill Median Salary by Tier\nrecord.json]
        K --> L[Quadratic Top-4 Skill Encoding\nskill_salary_avg + best_skill_salary]
        L --> M[GroupShuffleSplit by job_id\nPrevents Augmentation Leakage]
        M --> N[GridSearchCV Hyperparameter Tuning]
        N --> O[Trained XGBoost Regressor\nsalary_engi_way2.pkl]
    end

    subgraph Inference ["Phase 4: Streamlit Deployment & What-If Simulation"]
        O & K & P[domain_mapping.json] --> Q[Streamlit Web App\napp.py]
        Q --> R[Base Salary Prediction]
        R --> S[Exponential Decay Multiplier\nCollege Tier & Branch Calibration]
        S --> T[Final CTC Band: ₹X.X - Y.Y LPA]
        T --> U[Marginal Skill Upgrade Recommendations\nTop-3 High-ROI Skills]
    end
```

---

## 🔬 Data Pipeline & Methodology

The data pipeline and modeling workflows are organized into 4 modular Jupyter Notebooks in [`Data_prep_Notebooks/`](./Data_prep_Notebooks/):

### 1. Link Harvesting (`Step1_get_valid_jobcard_links.ipynb`)
- Traverses 1,599 Naukri.com search result pages across 4 key tech function areas (IT Software, DevOps/Cloud, Data/Analytics, Enterprise).
- Employs **Selenium WebDriver** and **BeautifulSoup** to parse dynamic React DOM elements.
- Filters strictly for job cards with explicitly disclosed compensation bands (`sal-wrap` selector present), eliminating uninformative "Not Disclosed" listings.
- Deduplicates URLs using an in-memory hash set and exports **3,314 unique listing URLs** to `job_links.txt`.

### 2. Deep Detail Extraction (`Step2_get_job_details_from_links.ipynb`)
- Programmatically navigates to each extracted job URL with automated delay throttling (`random.uniform(0.5, 1.0)s`) to respect server load.
- Extracts structured fields:
  - `title`: Role designation
  - `company`: Employer name and review metadata
  - `salary_raw`: String compensation range (e.g., `"15-19 Lacs P.A."`, `"80 Lacs-1.25 Cr P.A."`)
  - `experience`: Required experience range (e.g., `"6 - 11 years"`, `"6 Months - 2 Yrs"`)
  - `location`: Work location / multi-city tags
  - `skills`: Tagged skill labels
- Streams data incrementally to `final_market_data.jsonl` ensuring crash recovery and zero data loss.

### 3. Cleaning & Feature Engineering (`Step3_eda_Feature_enginerring_extraction.ipynb`)
- **Skill Normalization:** Canonicalizes 100+ raw variations into standard tokens (e.g., `react.js` $\to$ `react`, `azure openai` $\to$ `large language`, `html5` $\to$ `html_css`). Filters out rare skills appearing fewer than 17 times in the corpus, leaving ~130 robust canonical skills.
- **Salary & Experience Parsing:** Converts raw strings into numeric floats in LPA (Lakhs Per Annum) and years.
- **Company Tier Segmentation:** Computes a company pay-rate metric:
  $$\text{Pay Rate} = \frac{\text{Mean Disclosed Salary}}{\text{Mean Experience Requirement}}$$
  Companies are segmented into 3 market tiers:
  - **Tier 1 (Product / Unicorn):** Pay rate $\ge 85^{\text{th}}$ percentile AND mean salary $> ₹12.5$ LPA.
  - **Tier 2 (Consulting / Global MNC):** Pay rate $\ge 45^{\text{th}}$ percentile AND mean salary $> ₹8.5$ LPA.
  - **Tier 3 (IT Services / Mass Recruiter):** Baseline tier.
- **Role Categorization:** Maps job titles via regex rules into 7 canonical tech domains:
  1. `Data_Ai_and_Analytics`
  2. `Software_Engineering_and_QA`
  3. `Cloud_Devops_Security`
  4. `Erp_Crm_and_Enterprise`
  5. `UI_UX_and_Design`
  6. `It_Infrastructure_And_Network`
  7. `Others`
- **Data Augmentation:** Deconstructs each job posting into dual training observations—$(\text{Min Exp}, \text{Low Salary})$ and $(\text{Max Exp}, \text{High Salary})$—yielding 4,466 training points capturing the complete compensation envelope.

### 4. Skill Encoding & Model Training (`Step4_make_model.ipynb`)

#### Quadratic Top-4 Skill Encoding
Instead of high-dimensional one-hot vectors (130+ sparse binary columns), skills are transformed into market salary signals based on per-skill, per-tier median salaries ($S_i$ from `record.json`):

- **Top-4 Weighted Skill Pay (`skill_salary_avg`):**
  $$S_{\text{avg}} = \frac{\sum_{i=1}^{\min(4, k)} S_{(i)}^2}{\sum_{i=1}^{\min(4, k)} S_{(i)}}$$

- **Single Highest Skill Pay (`best_skill_salary`):**
  $$S_{\text{best}} = \max(S_1, S_2, \dots, S_k)$$

Where $S_{(i)}$ represents the descending-ordered median salaries of the candidate's skills at the given company tier. The quadratic weighting prioritizes top-tier, high-value skills over commoditized ones.

#### Training Setup & Leakage Prevention
- **GroupShuffleSplit:** Split on `job_id` ensures that both augmented points from the same original job listing remain strictly within either the train or test set.
- **Model:** XGBoost Regressor tuned via 3-fold cross-validated grid search.

```python
xgb_model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=3,
    subsample=1.0,
    colsample_bytree=0.6,
    enable_categorical=True,
    random_state=42
)
```

---

## 📈 Model Performance & Validation

### Regression Metrics
| Split | Mean Absolute Error (MAE) | $R^2$ Score |
|:---|:---:|:---:|
| **Train Set** | ₹ 2.705 LPA | 0.900 |
| **Test Set (Held-Out)** | **₹ 2.900 LPA** | **0.877** |

### Feature Importances
| Feature | Importance | Description |
|:---|:---:|:---|
| `experience` | **35.2%** | Total years of relevant professional experience |
| `company_tier` | **31.7%** | Target employer compensation tier (Tier 1/2/3) |
| `skill_salary_avg` | **18.3%** | Quadratic-weighted average of top-4 skill market values |
| `best_skill_salary` | **13.8%** | Maximum individual skill market value |
| `job_role` | **1.1%** | Broad domain category |

---

## 📐 Post-Processing & Calibration Formulas

Because public job postings represent industry hiring rather than campus placement packages, analytical calibration multipliers are applied to bridge the gap between academic background and professional tenure:

### College Tier & Branch Calibration (Freshers / Students)
For freshers, campus placement statistics establish baseline multipliers (relative to Tier-2 mechanical baseline):
- **College Tier Weights ($W_{\text{tier}}$):** Tier 1: `1.489` | Tier 2: `1.000` | Tier 3: `0.657`
- **Branch Weights ($W_{\text{branch}}$):** CSE/IT: `1.793` | ECE: `1.379` | EEE: `1.137` | Chemical: `1.051` | Mechanical: `1.000` | Metallurgy: `0.896` | Civil: `0.827`

$$M_{\text{raw}} = W_{\text{tier}} \times W_{\text{branch}}$$

$$M_{\text{effective}} = 1.0 + (M_{\text{raw}} - 1.0) \times e^{-0.3 \times \max(0, \, \text{Experience} - 2.0)}$$

### Experience Decay (Experienced Professionals)
For professionals with $< 8$ years of experience, the college tier effect decays exponentially as industry track record supersedes academic brand:

$$M_{\text{effective}} = 1.0 + (W_{\text{tier}} - 1.0) \times e^{-0.3 \times \text{Experience}}$$

$$\text{Final Predicted CTC} = \text{Model Prediction} \times M_{\text{effective}}$$

---

## 💡 What-If Skill Simulator & Marginal ROI

The inference engine in `app.py` implements marginal skill optimization:
1. Identifies all unselected skills within the user's selected domain role from `domain_mapping.json`.
2. Evaluates the candidate's feature vector with each candidate skill added individually:
   $$\Delta \text{CTC}_s = \text{Predict}(\text{Skills} \cup \{s\}) - \text{Predict}(\text{Skills})$$
3. Ranks skills where $\Delta \text{CTC}_s > 0$ and presents the **Top 3 Highest-ROI Skill Upgrades** to show the most lucrative technologies to learn next.

---

## 💻 Tech Stack & Dependencies

- **Data Sourcing:** `selenium`, `beautifulsoup4`, `requests`, `tqdm`
- **Data Engineering & Storage:** `pandas`, `numpy`, `sqlite3`
- **Machine Learning & Tuning:** `xgboost`, `scikit-learn`, `joblib`
- **Interpretability & Visualization:** `shap`, `matplotlib`, `seaborn`, `plotly`
- **Web Application:** `streamlit`
- **Package Management:** `uv` / `pip`

---

## 📂 Repository Structure

```
TechCTC_Github/
├── Data_prep_Notebooks/
│   ├── Step1_get_valid_jobcard_links.ipynb           # Scraping ~3.3k job URLs from Naukri
│   ├── Step2_get_job_details_from_links.ipynb        # Extracting titles, salaries, skills, experience
│   ├── Step3_eda_Feature_enginerring_extraction.ipynb # Normalization, tiering, SQLite export
│   └── Step4_make_model.ipynb                        # XGBoost training, CV, metrics, calibration
│
├── app.py                      # Streamlit application with inference & skill simulator
├── salary_engi_way2.pkl        # Serialized trained XGBoost model (~589 KB)
├── record.json                 # Per-skill, per-tier median compensation lookup table
├── domain_mapping.json         # Domain role to canonical skills taxonomy
├── final_market_data.jsonl     # Extracted raw scraped job listings (~3,314 records)
├── job_links.txt               # Extracted unique job listing URLs
├── dataset.db                  # SQLite database: raw scraped job records
├── final_dataset.db            # SQLite database: cleaned & engineered model data
│
├── Dockerfile                  # Container definition for reproducible deployment
├── pyproject.toml              # Project dependency declarations (uv managed)
├── requirements.txt            # Traditional requirements lockfile
└── README.md                   # Project technical documentation
```

---

## 🚀 Setup & Execution

### Option 1: Local Setup with `uv` (Recommended)

```bash
# Clone the repository
git clone https://github.com/101ayushraj/TrueCTC-Salary-Engine.git
cd TrueCTC-Salary-Engine

# Install dependencies using uv
pip install uv
uv sync

# Launch the Streamlit app
uv run streamlit run app.py
```

### Option 2: Local Setup with `pip`

```bash
# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run application
streamlit run app.py
```

The application will be accessible at `http://localhost:8501`.

### Option 3: Docker Container

```bash
# Build the Docker image
docker build -t techctc-engine .

# Run container on port 8501
docker run -p 8501:8501 techctc-engine
```

---

## 📄 License & Attribution

This project is licensed under the [MIT License](LICENSE). Data collected from publicly available listings on Naukri.com strictly for academic, research, and educational demonstration purposes.
