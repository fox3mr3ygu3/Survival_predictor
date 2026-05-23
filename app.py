"""
Survival Predictor — Interactive Streamlit App
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Survival Predictor",
    page_icon="🎯",
    layout="centered",
)

st.title("🎯 Survival Predictor")
st.caption("Fill in the person's details to predict survival probability.")

# ─────────────────────────────────────────────
# LOAD MODEL & ENCODER
# ─────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model   = joblib.load('model.pkl')
    encoder = joblib.load('encoder.pkl')
    return model, encoder

try:
    model, encoder = load_artifacts()
    st.success("Model loaded successfully.", icon="✅")
except FileNotFoundError:
    st.error("model.pkl or encoder.pkl not found. Run train.py first.")
    st.stop()

# ─────────────────────────────────────────────
# DROPDOWN OPTIONS
# ─────────────────────────────────────────────
PROFESSIONS = [
    "Accountant","Astronomer","Athlete","Baker","Barber","Beekeeper","Blacksmith",
    "Bodyguard","Botanist","Butcher","Carpenter","Chef","Chemist","Civil Engineer",
    "Coast Guard","Combat Engineer","Combat Medic","Construction Worker","Criminal",
    "Cyber Warfare Specialist","Demolitions Expert","Dentist","Driver / Trucker",
    "Electrician","Electrician Technician","Emergency Doctor","Farmer","Field Commander",
    "Field Surgeon","Fighter Pilot","Filmmaker","Firefighter","Fisherman","Food Scientist",
    "Forester","General Practitioner","Geologist","HVAC Technician","Helicopter Pilot",
    "Historian","Homemaker","Hunter","Infantry Soldier","Journalist","Lab Technician",
    "Lawyer","Linguist","Locksmith","Marine","Marine Biologist","Martial Artist","Mason",
    "Mechanic","Mechanical Engineer","Military Driver","Military Intelligence Officer",
    "NBC Specialist","Navy SEAL","Nuclear Engineer","Nurse","Office Worker","Paramedic",
    "Pharmacist","Photographer","Physicist","Plumber","Police Officer","Prison Guard",
    "Professor","Psychiatrist","Psychologist","Radio Operator","Recon Specialist",
    "Rock Climber","Search & Rescue Officer","Security Guard","Shepherd","Shopkeeper",
    "Sniper","Software Engineer","Special Forces","Student","Submarine Officer",
    "Supply Officer","Swimmer","Tailor","Teacher","Translator","Trauma Surgeon",
    "Unemployed","Veterinarian","Welder",
]

HEALTH_CONDITIONS = [
    "Alcoholic","Anxiety","Arthritis","Asthma","Bipolar","Blind","Cancer",
    "Color Blind","Deaf","Depression","Diabetes","Drug Addict","Epilepsy","HIV",
    "Healthy","Heart Disease","Hemophilia","Hypertension","Injured","Kidney Disease",
    "Medication Dependent","Missing Limb","PTSD","Partial Hearing","Partial Vision",
    "Prosthetic Limb","Schizophrenia","Smoker","Tuberculosis","Wheelchair Bound",
]

INVENTORY = [
    "ATV","Aircraft Carrier","Antibiotics","Antidotes (general)","Antiseptic",
    "Armored Personnel Carrier","Assault Rifle","Attack Helicopter","Axe","Bandage Kit",
    "Basic Med Kit","Batteries","Bear Trap","Bicycle","Blood Bags","Boat / Raft",
    "Body Armor (Level II)","Body Armor (Level IV)","Bow & Arrows","Camouflage Gear",
    "Canned Food","Canoe / Kayak","Carpentry Tools","Chemical Reagents","Chinook",
    "Climbing Harness","Combat Knife","Compass","Cooking Oil","Crossbow",
    "Decontamination Kit","Defibrillator (AED)","Destroyer","Disinfectant (bulk)",
    "Diving Gear","Dried Meat","Drone","Drone (Military)","Duct Tape",
    "Electrical Toolkit","Emergency Radio (beacon)","Encrypted Device","Energy Bars",
    "Explosives (C4)","Fighter Bomber","Fighter Jet","Fire Extinguisher",
    "Fire Starting Kit","Fireproof Suit","Fishing Gear","Flashlight","Flour & Dry Goods",
    "Fuel (jerry can)","GPS Device","Gas Mask","Geiger Counter","Glue & Sealant",
    "Grenade","Hacking Toolkit (USB)","Ham Radio","Hand Axe","Handgun","Hard Hat",
    "Hazmat Suit","Headlamp","Honey","Horse","Hovercraft","Humvee","Hunting Knife",
    "Hunting Rifle","IV Fluids","Infantry Fighting Vehicle","Inflatable Assault Raft",
    "Insulated Gloves","Laptop","Life Jacket","Lockpick Set","MRAP","MRE Rations",
    "Machete","Matches / Lighter","Mechanic Toolkit","Metal Stock","Military Speedboat",
    "Military Truck","Motorcycle","Motorcycle (Military)","NBC Suit","Nails & Screws",
    "Night Vision Goggles","Ocean Charts","Painkillers","Parachute",
    "Parachute (Military HALO)","Patrol Boat","Pepper Spray","Pickaxe","Plumbing Tools",
    "Portable Generator","Portable Stove","Potassium Iodide","Power Bank",
    "Psychiatric Meds","Radiation Suit","Radio Communicator","Road Map","Rope (30m)",
    "Sailboat","Salt","Satellite Phone","Sedatives","Seeds (assorted)","Shotgun",
    "Shovel","Signal Flares","Signal Jammer","Signal Mirror","Sleeping Bag","Smartphone",
    "Sniper Rifle","Snowcat","Snowmobile","Solar Charger","Spare Parts (assorted)",
    "Spear","Star Charts","Stealth Aircraft","Submarine","Surgical Kit","Switchblade",
    "Tactical Backpack","Tank","Taser","Tent","Thermal Clothing","Thread & Fabric",
    "Topographic Map","Transport Helicopter","Trauma Kit","Vehicle Keys (truck)",
    "Vitamins","Walkie Talkie","Water (bottled)","Water Purification Chemicals",
    "Water Purifier","Water Storage (20L)","Welding Kit","Wetsuit","Winter Boots",
    "Wire","Wood Planks",
]

SKILLS = [
    "ATV Riding","Acrobatics","Animal Husbandry","Archery","Beekeeping","Butchering",
    "CPR","Camouflage","Chemical Knowledge","Close Combat","Construction",
    "Counter-Surveillance","Crowd Control","Deception","Decision Making Under Pressure",
    "Dentistry","Diagnosis","Diplomacy","Disguise","Diving","Driving (civilian)",
    "Driving (military)","Electrical Wiring","Electronics Repair","Endurance Running",
    "Escape & Evasion","Explosives Handling","Farming","Fire Starting","First Aid",
    "Fishing","Food Preservation","Foraging","Foreign Languages","Guerrilla Warfare",
    "Hacking","Hand-to-Hand Combat","Herbalism","Horse Riding","Hunting","Interrogation",
    "Irrigation","Knife Fighting","Knot Tying","Leadership","Lockpicking","Marksmanship",
    "Martial Arts","Mechanical Repair","Mental Health Counseling","Morale Boosting",
    "Morse Code","Motorcycle Riding","Navigation","Negotiation","Nuclear Knowledge",
    "Parkour","Persuasion","Pharmacy Knowledge","Pickpocketing","Piloting (helicopter)",
    "Piloting (jet)","Plant Identification","Plumbing","Poison Treatment","Psychology",
    "Radiation Detection","Radio Operation","Rock Climbing","Rope Climbing","Sailing",
    "Seed Saving","Shelter Building","Sign Language","Signal Reading","Sneaking",
    "Sniping","Sprinting","Storytelling","Strategic Planning","Submarine Operation",
    "Surgery","Surveillance","Swimming","Tactical Defense","Teaching","Tracking",
    "Trading","Translation","Trapping","Trauma Care","Veterinary Care","Water Sourcing",
    "Weightlifting","Welding","Wound Dressing",
]

# ─────────────────────────────────────────────
# INPUT FORM
# ─────────────────────────────────────────────
st.divider()
st.subheader("Person Details")

col1, col2 = st.columns(2)

with col1:
    gender           = st.selectbox("Gender",     ["male", "female"])
    age              = st.slider("Age",            10, 60, 28)
    body_type        = st.selectbox("Body type",  ["Skinny", "Average", "Athletic", "Muscular", "Overweight"])
    height_m         = st.slider("Height (m)",    1.50, 2.00, 1.75, step=0.02)
    experience_years = st.slider("Experience (years)", 0, 50, 5)

with col2:
    profession       = st.selectbox("Profession",       PROFESSIONS,       index=PROFESSIONS.index("Combat Medic"))
    health_condition = st.selectbox("Health condition", HEALTH_CONDITIONS, index=HEALTH_CONDITIONS.index("Healthy"))
    inventory        = st.selectbox("Inventory item",   INVENTORY,         index=INVENTORY.index("Trauma Kit"))
    skill            = st.selectbox("Skill",            SKILLS,            index=SKILLS.index("First Aid"))

# ─────────────────────────────────────────────
# PREDICT
# ─────────────────────────────────────────────
st.divider()

if st.button("Predict survival", type="primary", use_container_width=True):

    body_order = {"Skinny": 0, "Average": 1, "Athletic": 2, "Muscular": 3, "Overweight": 4}

    new_person = pd.DataFrame([{
        "gender"          : 0 if gender == "male" else 1,
        "age"             : float(age),
        "body_type"       : body_order[body_type],
        "height_m"        : float(height_m),
        "profession"      : profession,
        "experience_years": float(experience_years),
        "health_condition": health_condition,
        "inventory"       : inventory,
        "skill"           : skill,
    }])

    new_enc  = encoder.transform(new_person)
    prob     = model.predict_proba(new_enc)[0][1]
    pred     = model.predict(new_enc)[0]

    # ── Result display ──
    st.subheader("Result")

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Survival probability", f"{prob:.1%}")
    col_b.metric("Verdict",  "Survived ✅" if pred == 1 else "Not survived ❌")
    col_c.metric("Confidence", "High" if abs(prob - 0.5) > 0.3 else "Medium" if abs(prob - 0.5) > 0.15 else "Low")

    # Progress bar
    st.progress(float(prob), text=f"{prob:.1%} chance of survival")

    # Breakdown
    with st.expander("Input summary"):
        st.dataframe(new_person, use_container_width=True)