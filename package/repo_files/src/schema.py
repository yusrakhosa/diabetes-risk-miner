"""Feature schema for the CDC Diabetes Health Indicators dataset (UCI id 891).
Owner: Yusra. Used by the notebooks and by the Streamlit app form."""

TARGET = "Diabetes_binary"

AGE_LABELS = {1: "18-24", 2: "25-29", 3: "30-34", 4: "35-39", 5: "40-44", 6: "45-49", 7: "50-54",
              8: "55-59", 9: "60-64", 10: "65-69", 11: "70-74", 12: "75-79", 13: "80+"}
EDU_LABELS = {1: "Never attended / kindergarten only", 2: "Grades 1-8", 3: "Grades 9-11",
              4: "Grade 12 / GED", 5: "Some college / technical school", 6: "College graduate"}
INCOME_LABELS = {1: "< $10k", 2: "$10-15k", 3: "$15-20k", 4: "$20-25k", 5: "$25-35k",
                 6: "$35-50k", 7: "$50-75k", 8: ">= $75k"}
GENHLTH_LABELS = {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"}
YESNO = {0: "No", 1: "Yes"}

# name -> (label, type, min, max, codes or None, default)
_F = {
    "HighBP": ("High blood pressure", "binary", 0, 1, YESNO, 0),
    "HighChol": ("High cholesterol", "binary", 0, 1, YESNO, 0),
    "CholCheck": ("Cholesterol check in last 5 years", "binary", 0, 1, YESNO, 1),
    "BMI": ("Body Mass Index", "numeric", 12, 98, None, 27),
    "Smoker": ("Smoked at least 100 cigarettes in lifetime", "binary", 0, 1, YESNO, 0),
    "Stroke": ("Ever told had a stroke", "binary", 0, 1, YESNO, 0),
    "HeartDiseaseorAttack": ("Coronary heart disease or heart attack", "binary", 0, 1, YESNO, 0),
    "PhysActivity": ("Physical activity in past 30 days (non-job)", "binary", 0, 1, YESNO, 1),
    "Fruits": ("Eats fruit daily", "binary", 0, 1, YESNO, 1),
    "Veggies": ("Eats vegetables daily", "binary", 0, 1, YESNO, 1),
    "HvyAlcoholConsump": ("Heavy alcohol consumption", "binary", 0, 1, YESNO, 0),
    "AnyHealthcare": ("Has any health-care coverage", "binary", 0, 1, YESNO, 1),
    "NoDocbcCost": ("Could not see doctor because of cost (past 12 mo)", "binary", 0, 1, YESNO, 0),
    "GenHlth": ("General health (1 excellent - 5 poor)", "ordinal", 1, 5, GENHLTH_LABELS, 3),
    "MentHlth": ("Days of poor mental health (past 30)", "numeric", 0, 30, None, 0),
    "PhysHlth": ("Days of poor physical health (past 30)", "numeric", 0, 30, None, 0),
    "DiffWalk": ("Serious difficulty walking / climbing stairs", "binary", 0, 1, YESNO, 0),
    "Sex": ("Sex (0 female, 1 male)", "binary", 0, 1, {0: "Female", 1: "Male"}, 0),
    "Age": ("Age group (13 bands)", "ordinal", 1, 13, AGE_LABELS, 7),
    "Education": ("Education level (1-6)", "ordinal", 1, 6, EDU_LABELS, 5),
    "Income": ("Income band (1-8)", "ordinal", 1, 8, INCOME_LABELS, 6),
}

FEATURES = list(_F.keys())            # the 21 predictor columns, in dataset order
ALL_COLUMNS = FEATURES + [TARGET]

FEATURE_SCHEMA = {
    k: {"label": v[0], "type": v[1], "min": v[2], "max": v[3],
        "codes": ({str(a): b for a, b in v[4].items()} if v[4] else None), "default": v[5]}
    for k, v in _F.items()
}
