# app.py
import streamlit as st
import pandas as pd
import numpy as np

@st.cache_data
def load_data(path="megaGymDataset.csv"):
    df = pd.read_csv(path, index_col=0)
    # Normalize some columns for easier matching
    for c in ["Type","BodyPart","Equipment","Level"]:
        df[c] = df[c].astype(str).str.strip()
    # Convert Rating to numeric
    df['Rating'] = pd.to_numeric(df['Rating'], errors='coerce')
    return df

@st.cache_data
def compute_fallback_ratings(df):
    # Simple fallback strategy:
    # 1) Use actual Rating when available.
    # 2) Else use mean Rating per (BodyPart) if exists.
    # 3) Else use mean Rating per (Type).
    # 4) Else use global mean.
    df_res = df.copy()
    global_mean = df['Rating'].mean()
    mean_by_body = df.groupby('BodyPart')['Rating'].mean()
    mean_by_type = df.groupby('Type')['Rating'].mean()

    def get_final_rating(row):
        if not pd.isna(row['Rating']):
            return row['Rating']
        bp = row['BodyPart']
        tp = row['Type']
        if pd.notna(mean_by_body.get(bp)) and not np.isnan(mean_by_body.get(bp)):
            return float(mean_by_body.get(bp))
        if pd.notna(mean_by_type.get(tp)) and not np.isnan(mean_by_type.get(tp)):
            return float(mean_by_type.get(tp))
        return float(global_mean) if not np.isnan(global_mean) else 0.0

    df_res['Final_Rating'] = df_res.apply(get_final_rating, axis=1)
    # If Desc missing, fill with placeholder
    df_res['Desc'] = df_res['Desc'].fillna("No description available.")
    return df_res

def main():
    st.set_page_config(page_title="Workout Recommender", layout="wide")
    st.title("Workout / Exercise Recommender")

    st.sidebar.header("Filters")
    df = load_data("megaGymDataset.csv")
    df = df.dropna(subset=['Title'], how='any')
    df_final = compute_fallback_ratings(df)

    # Sidebar filters - include "All" option
    bodyparts = ["All"] + sorted(df_final['BodyPart'].dropna().unique().tolist())
    types = ["All"] + sorted(df_final['Type'].dropna().unique().tolist())
    equipments = ["All"] + sorted(df_final['Equipment'].dropna().unique().tolist())
    levels = ["All"] + sorted(df_final['Level'].dropna().unique().tolist())

    selected_body = st.sidebar.selectbox("Body part", bodyparts, index=0)
    selected_type = st.sidebar.selectbox("Exercise type", types, index=0)
    selected_equip = st.sidebar.selectbox("Equipment", equipments, index=0)
    selected_level = st.sidebar.selectbox("Level", levels, index=0)

    max_results = st.sidebar.slider("Max results", 1, 20, 5)

    # Filtering
    mask = pd.Series(True, index=df_final.index)
    if selected_body != "All":
        mask &= df_final['BodyPart'] == selected_body
    if selected_type != "All":
        mask &= df_final['Type'] == selected_type
    if selected_equip != "All":
        mask &= df_final['Equipment'] == selected_equip
    if selected_level != "All":
        mask &= df_final['Level'] == selected_level

    candidates = df_final[mask].copy()

    if candidates.empty:
        st.warning("No exact matches found. Try changing filters or selecting 'All'.")
        # fallback: show top overall by Final_Rating
        top = df_final.sort_values("Final_Rating", ascending=False).head(max_results)
    else:
        top = candidates.sort_values("Final_Rating", ascending=False).head(max_results)

    st.subheader(f"Top {len(top)} recommendations")
    for i, row in top.iterrows():
        with st.expander(f"{row['Title']} — Rating: {row['Final_Rating']:.2f}"):
            st.markdown(f"**Body part:** {row['BodyPart']}  \n**Type:** {row['Type']}  \n**Equipment:** {row['Equipment']}  \n**Level:** {row['Level']}")
            st.markdown("**Description:**")
            st.write(row['Desc'])
            if pd.notna(row.get('Rating')):
                st.caption("Actual rating available in dataset.")
            else:
                st.caption("Rating was predicted/fallback because original dataset had no rating.")

    # st.sidebar.markdown("---")
    # st.sidebar.write(f"Dataset rows: {len(df_final)}")
    # st.sidebar.write(f"Columns: {', '.join(df_final.columns)}")

if __name__ == "__main__":
    main()
