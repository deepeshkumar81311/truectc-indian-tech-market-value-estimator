import streamlit as st
import pandas as pd
import joblib
import numpy as np
import json

#-----------set page
st.set_page_config(
    page_title="TrueCTC | Tech Market Value Intelligence",
    layout="wide",
    initial_sidebar_state="collapsed"
)


#------------load data and caches
@st.cache_data
def load_record():
    with open("record.json", "r") as f:
        return json.load(f)

@st.cache_data
def load_domain_mapping():
    with open("domain_mapping.json", "r") as f:
        return json.load(f)

@st.cache_resource
def load_xg_model():
    return joblib.load('salary_engi_way2.pkl')

def average(salary):
    return sum((item**2 for item in sorted(salary,reverse=True)[:4]))/sum(sorted(salary,reverse=True)[:4])

model = load_xg_model()
record=load_record()
domain_mapping=load_domain_mapping()


#---------funcitons
def get_input_data_for_model(selected_skills, company_tier, role, experience):
    skill_list_pay = [record[skill].get(company_tier, record[skill]["all_time_median"]) for skill in selected_skills]

    skill_pay = {
        'skill_salary_avg': average(skill_list_pay),
        'best_skill_salary': float(max(skill_list_pay))
        # 'skill_count':len(skill_list_pay)
    }
    

    core_features = {
        'company_tier': [company_tier],            
        'job_role': [role],         
        'experience': [experience]    
    }
    final_input_dict = {**core_features, **skill_pay}
    input_data = pd.DataFrame(final_input_dict)
    input_data['company_tier'] = input_data['company_tier'].astype('category')
    input_data['job_role'] = input_data['job_role'].astype('category')

    return input_data

collage_tier_factor={'Tier 1': 1.489, 'Tier 2': 1.0, 'Tier 3': 0.657}

barnch_factor={'CSE / IT': 1.793,
 'ECE / Electronics': 1.379,
 'EEE / Electrical': 1.137,
 'Mechanical': 1.0,
 'Civil': 0.827,
 'Chemical': 1.051,
 'Metallurgy / Materials': 0.896}

if 'is_student' not in st.session_state:
    st.session_state.is_student = False

def get_effactive_mul(is_student, experience, tier_key, branch_key):
    if is_student:
        # Calculate the Grace Period Decay
        tier_weight = collage_tier_factor[tier_key]
        branch_weight = barnch_factor[branch_key]
        
        raw_multiplier = tier_weight * branch_weight
        decay_years = max(0, experience - 2.0)
        k = 0.3
        effective_multiplier = 1.0 + (raw_multiplier - 1.0) * np.exp(-k * decay_years)
        return effective_multiplier
    else:
        tier_weight = collage_tier_factor[tier_key]
        k = 0.3
        effective_multiplier = 1.0 + (tier_weight  - 1.0) * np.exp(-k * experience)
        return effective_multiplier


#----------------UI

st.title("TrueCTC")
st.markdown("Tech Market valuation using web scraped data from Naukri.com and branch-wise placement stats (median) for Tier 1, 2, and 3 colleges")
st.divider()

# UI mapping
ROLE_MAPPING = {
    'Data_Ai_and_Analytics': 'Data, AI & Analytics',
    'Software_Engineering_and_QA': 'Software Engineering & QA',
    'Cloud_Devops_Security': 'Cloud, DevOps & Security',
    'Erp_Crm_and_Enterprise': 'ERP, CRM & Enterprise',
    'UI_UX_and_Design': 'UI/UX & Design',
    'It_Infrastructure_And_Network': 'IT Infrastructure & Network',
    'Others': 'Others'
}

COMPANY_TIER_MAPPING = {
    'tier_1_product': 'Tier 1 (Top Product/Unicorn)',
    'tier_2_consulting': 'Tier 2 (Global Consulting/MNC)',
    'tier_3_service': 'Tier 3 (IT Services/Mass Recruiter)'
}

st.markdown("#### 1. Candidate Profile")
col1, col2= st.columns(2)

with col1:
    st.checkbox("I am a College Student / Fresher", key='is_student')

    if st.session_state.is_student:
            tier_key = st.selectbox("College Tier", options=list(collage_tier_factor.keys()))
            branch_key = st.selectbox("Related Branch", options=list(barnch_factor.keys()))
            experience=0
    else:
        tier_key = "Tier 2" # Fallback
        experience = st.number_input("Years of Experience", min_value=0.0, max_value=30.0, step=0.5)
        if experience < 8:
            tier_key = st.selectbox(
                "College Tier",
                options=list(collage_tier_factor.keys()),
                help="College tier factor applies up to 8 years of experience."
            )

with col2:
    display_role = st.selectbox(
        "Target Job Role", 
        options=list(ROLE_MAPPING.keys()), 
        format_func=lambda x: ROLE_MAPPING[x]
    )
    display_company = st.selectbox(
            "Target Company Tier", 
            options=list(COMPANY_TIER_MAPPING.keys()), 
            format_func=lambda x: COMPANY_TIER_MAPPING[x]
    )
    if not st.session_state.is_student:
         branch_key = 'Mechanical'

st.markdown("#### 2. Technical Details")
selected_skills = st.multiselect(
    "Select your core skills:", 
    options=domain_mapping[display_role]
)

st.divider()

if st.button("Generate Market Valuation", type="primary"):
    if experience<2 and not st.session_state.is_student:
            st.error("Minimum experience should be 2 Years")
            st.stop()

    if not selected_skills:
        st.warning("Please select at least one skill before calculating the Market value.")
        st.stop()

    with st.spinner("Analyzing market data and isolating skill premiums..."):
        effective_multiplier = get_effactive_mul(st.session_state.is_student,experience,tier_key,branch_key)
        input_data=get_input_data_for_model(selected_skills,display_company,display_role,experience)
        main_prediction = model.predict(input_data)[0] * effective_multiplier
        res_col1, res_col2 = st.columns([1, 1])
        with res_col1:
            st.metric(
                label="Estimated Market CTC", 
                value=f"₹{main_prediction-1.325:,.1f} - {main_prediction+1.325:,.1f} LPA"
            )
            with res_col2:
                st.info(f"**Context**: Benchmarked against **{COMPANY_TIER_MAPPING[display_company]}** companies for **{ROLE_MAPPING[display_role]}** talent.")
                       
        added_skill_package={}
        role_skills=domain_mapping[display_role]
        for item in role_skills :
            if item not in selected_skills:
                test_sills=selected_skills + [item]
                input_data=get_input_data_for_model(test_sills,display_company,display_role,experience)
                prediction = model.predict(input_data)[0] * effective_multiplier
                added_skill_package[item]=prediction
        
        sorted_added_skill_package = dict(sorted(added_skill_package.items(), key=lambda item: item[1],reverse=True))
        prfitable={k: v for k, v in sorted_added_skill_package.items() if v > main_prediction}
        first_3 = dict(list(prfitable.items())[:3])
        if first_3 :
            st.divider()
            st.markdown("###  High-ROI Skill Upgrades")
            st.write("Adding these specific technologies to your profile yields the highest absolute Market Value jumps.")
            
            skills_cols=st.columns(len(first_3))
            for i,(key,value) in enumerate(first_3.items()):
                with skills_cols[i]:
                    st.metric(
                    label=f"Learn : {key}",
                    value=f"₹{value-1.325:,.1f} to ₹{value+1.325:,.1f} LPA"
                    )



