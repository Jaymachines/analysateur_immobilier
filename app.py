import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import os
from dotenv import load_dotenv
from google import genai

# Configuration de la page Streamlit
st.set_page_config(page_title="Analyseur Immobilier King County", layout="wide")

st.title("Analyseur Immobilier - Comté de King")

# --- INITIALISATION DE L'IA ---
load_dotenv() # Charge les variables du fichier .env
api_key = os.getenv("GOOGLE_API_KEY")

# Vérifie si la clé est présente avant de créer le client
if api_key:
    client = genai.Client(api_key=api_key)
else:
    client = None
    st.error("⚠️ Clé API introuvable. Vérifiez votre fichier .env")

# --- CHARGEMENT DES DONNÉES ---
@st.cache_data
def load_data():
    return pd.read_csv('kc_house_data.csv')

df = load_data()

# --- CRÉATION DES ONGLETS ---
tab1, tab2 = st.tabs(["Onglet 1: Filtres et Métriques", "Onglet 2: Comparables"])

# ==========================================
# ONGLET 1 : ANALYSE GLOBALE DU MARCHÉ
# ==========================================
with tab1:
    st.header("Exploration du marché immobilier")
    
    col1, col2 = st.columns(2)
    with col1:
        prix_min, prix_max = st.slider("Plage de prix ($)", int(df['price'].min()), int(df['price'].max()), (int(df['price'].min()), 1000000))
    with col2:
        condition_min = st.slider("Condition minimum (1 à 5)", 1, 5, 3)
        
    df_filtered = df[(df['price'] >= prix_min) & (df['price'] <= prix_max) & (df['condition'] >= condition_min)]
    
    m1, m2, m3 = st.columns(3)
    m1.metric("Propriétés correspondantes", f"{len(df_filtered)}")
    
    if not df_filtered.empty:
        m2.metric("Prix moyen", f"{df_filtered['price'].mean():,.0f} $")
        m3.metric("Superficie moyenne", f"{df_filtered['sqft_living'].mean():,.0f} pi²")
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        ax1.hist(df_filtered['price'], bins=30, color='skyblue', edgecolor='black')
        ax1.set_title('Distribution des prix')
        ax2.scatter(df_filtered['sqft_living'], df_filtered['price'], alpha=0.4, color='coral')
        ax2.set_title('Prix vs Superficie de vie')
        st.pyplot(fig)
    
    # RÉSUMÉ LLM
    st.subheader("Résumé analytique (IA Gemini)")
    if st.button("Générer l'analyse du marché"):
        if client and not df_filtered.empty:
            with st.spinner("Analyse en cours..."):
                prompt = f"Tu es un analyste immobilier. Rédige un bref résumé (3 phrases max) sur ce segment de marché : il contient {len(df_filtered)} propriétés, le prix moyen est de {df_filtered['price'].mean():.0f}$, et la condition minimale est de {condition_min}/5."
                response = client.models.generate_content(model="gemini-3.1-flash-lite-preview", contents=prompt)
                st.success(response.text)
        elif not client:
            st.warning("Veuillez configurer votre clé API dans le fichier .env.")

# ==========================================
# ONGLET 2 : SÉLECTION ET COMPARABLES
# ==========================================
with tab2:
    st.header("Analyse d'une propriété et comparables")
    
    propriete_id = st.selectbox("Choisissez l'ID d'une propriété à analyser :", df['id'].head(100))
    maison_choisie = df[df['id'] == propriete_id].iloc[0]
    
    c1, c2, c3 = st.columns(3)
    c1.metric("Prix demandé", f"{maison_choisie['price']:,.0f} $")
    c2.metric("Chambres", int(maison_choisie['bedrooms']))
    c3.metric("Salles de bain", maison_choisie['bathrooms'])
    
    st.write(f"**Superficie :** {maison_choisie['sqft_living']} pi² | **Année :** {maison_choisie['yr_built']} | **Condition :** {maison_choisie['condition']}/5")
        
    sqft_min, sqft_max = maison_choisie['sqft_living'] * 0.8, maison_choisie['sqft_living'] * 1.2
    comparables = df[(df['zipcode'] == maison_choisie['zipcode']) & (df['id'] != propriete_id) & (df['sqft_living'] >= sqft_min) & (df['sqft_living'] <= sqft_max)]
    
    if len(comparables) > 0:
        fig2, ax = plt.subplots(figsize=(10, 5))
        ax.scatter(comparables['sqft_living'], comparables['price'], color='gray', alpha=0.6, label='Comparables locaux')
        ax.scatter(maison_choisie['sqft_living'], maison_choisie['price'], color='red', s=150, edgecolor='black', label='Propriété analysée')
        ax.set_title(f'Comparaison dans le code postal {maison_choisie["zipcode"]}')
        ax.legend()
        st.pyplot(fig2)
        
        # RECOMMANDATION LLM
        st.subheader("Recommandation d'investissement (IA Gemini)")
        if st.button("Générer la recommandation", key="btn_reco"):
            if client:
                with st.spinner("Rédaction de la recommandation..."):
                    prix_moyen_comp = comparables['price'].mean()
                    prompt = f"Tu conseilles un fonds d'investissement. La propriété ciblée coûte {maison_choisie['price']}$. Le prix moyen des {len(comparables)} comparables dans le même secteur est de {prix_moyen_comp:.0f}$. Indique si la maison est surévaluée ou sous-évaluée et donne une recommandation concise (2-3 phrases)."
                    response = client.models.generate_content(model="gemini-3.1-flash-lite-preview", contents=prompt)
                    st.info(response.text)
            else:
                 st.warning("Veuillez configurer votre clé API dans le fichier .env.")
    else:
        st.warning("Pas assez de comparables pour cette propriété.")
        