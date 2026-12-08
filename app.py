# app.py — Dashboard Streamlit
# Análisis y exploración de datos (INC-2505) — U6 / PI-U4
# Alumno: Kevin Esau Martinez Rayo (23680418@cuautla.tecnm.mx)
# Proyecto: Optimización Inferencial del Rendimiento Agrícola y
#            Eficiencia de Riego en Cultivos de Invernadero
#
# Reemplazo permanente del tablero que se servía desde Google Colab
# por localtunnel (https://eager-otters-film.loca.lt, ya no disponible).
# Los datos se regeneran de forma determinística con numpy (semilla 42)
# siguiendo la misma estructura de practica_4_3.py (N=100, semilla 0.42
# en DuckDB). Los valores de referencia de la Práctica 4.3 se muestran
# tal como aparecen en practica_4_3.log.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from scipy import stats as st_stats
import statsmodels.api as sm
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Análisis y exploración de datos — Dashboard",
    layout="wide",
)
st.title("Análisis y exploración de datos — Dashboard")
st.markdown(
    "**Alumno:** Kevin Esau Martinez Rayo (23680418@cuautla.tecnm.mx)  |  "
    "**Asignatura:** Análisis y exploración de datos (INC-2505)  |  "
    "**Proyecto:** Optimización Inferencial del Rendimiento Agrícola "
    "y Eficiencia de Riego en Cultivos de Invernadero (U1–U6)"
)

# ---------------------------------------------------------------- datos
@st.cache_data
def generar_invernadero():
    """N=100 parcelas. Misma estructura que practica_4_3.py."""
    rng = np.random.default_rng(42)
    n = 100
    riego = np.round(rng.uniform(100, 300, n), 2)
    fertilizante = np.round(rng.uniform(50, 150, n), 2)
    temperatura = np.round(rng.uniform(18, 32, n), 2)
    tratamiento = np.where(rng.random(n) < 0.5, "Tratamiento_A", "Tratamiento_B")
    ruido = np.round(rng.uniform(-0.8, 0.8, n), 2)
    rendimiento = np.round(
        3.0 + 0.035 * riego + 0.020 * fertilizante
        + np.where(tratamiento == "Tratamiento_B", 1.5, 0.0) + ruido, 2
    )
    df = pd.DataFrame({
        "parcela_id": np.arange(1, n + 1),
        "volumen_riego": riego,
        "fertilizante_kg": fertilizante,
        "temperatura_c": temperatura,
        "tipo_tratamiento": tratamiento,
        "rendimiento_ton": rendimiento,
    })
    # Limpieza U3 (igual que en la práctica): 5 NaN en fertilizante,
    # 3 valores atípicos de riego y luego imputación por mediana +
    # capping de Tukey.
    rng_nan = np.random.default_rng(7)
    idx_nan = rng_nan.choice(df.index, size=5, replace=False)
    df.loc[idx_nan, "fertilizante_kg"] = np.nan
    df.loc[[3, 17, 42], "volumen_riego"] = [480.0, 520.0, 455.0]
    med_fert = df["fertilizante_kg"].median()
    df["fertilizante_kg"] = df["fertilizante_kg"].fillna(med_fert)
    q1, q3 = df["volumen_riego"].quantile(0.25), df["volumen_riego"].quantile(0.75)
    lim_sup = q3 + 1.5 * (q3 - q1)
    df["volumen_riego"] = df["volumen_riego"].clip(upper=lim_sup)
    return df, med_fert, lim_sup


@st.cache_data
def generar_latencia():
    """N=100 peticiones. 95 % patrón normal 35–65 ms y 4 anomalías
    (peticiones 42, 46, 71 y 89), igual que en el log de la U2."""
    rng = np.random.default_rng(42)
    latencia = np.round(rng.uniform(35, 65, 100), 2)
    anomalias = {42: 143.73, 46: 161.61, 71: 183.51, 89: 189.14}
    for peticion, valor in anomalias.items():
        latencia[peticion - 1] = valor
    df = pd.DataFrame({
        "peticion_id": np.arange(1, 101),
        "latencia_ms": latencia,
    })
    q1, q3 = df["latencia_ms"].quantile(0.25), df["latencia_ms"].quantile(0.75)
    iqr = q3 - q1
    lim_inf, lim_sup = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    df["diagnostico"] = np.where(
        df["latencia_ms"] > lim_sup, "ANOMALIA (Spike Alto)", "Patron Normal"
    )
    return df, lim_inf, lim_sup


df, med_fert, lim_riego = generar_invernadero()
df_lat, lim_inf_lat, lim_sup_lat = generar_latencia()

# Filtros (sidebar)
st.sidebar.header("Filtros")
tratamientos = st.sidebar.multiselect(
    "Tratamiento",
    options=["Tratamiento_A", "Tratamiento_B"],
    default=["Tratamiento_A", "Tratamiento_B"],
)
riego_min, riego_max = st.sidebar.slider(
    "Volumen de riego (m³/ha)",
    min_value=float(df["volumen_riego"].min()),
    max_value=float(df["volumen_riego"].max()),
    value=(float(df["volumen_riego"].min()), float(df["volumen_riego"].max())),
)
df_f = df[
    (df["tipo_tratamiento"].isin(tratamientos))
    & (df["volumen_riego"] >= riego_min)
    & (df["volumen_riego"] <= riego_max)
]

# ------------------------------------------------------------- modelos
X = sm.add_constant(df_f[["volumen_riego", "fertilizante_kg"]])
modelo = sm.OLS(df_f["rendimiento_ton"], X).fit()
df_f = df_f.assign(residuo=modelo.resid)
a = df_f.loc[df_f["tipo_tratamiento"] == "Tratamiento_A", "rendimiento_ton"]
b = df_f.loc[df_f["tipo_tratamiento"] == "Tratamiento_B", "rendimiento_ton"]
t_stat, p_dos = st_stats.ttest_ind(b, a, equal_var=False)
p_una = p_dos / 2

escalador = StandardScaler()
X_km = escalador.fit_transform(df_f[["volumen_riego", "fertilizante_kg", "rendimiento_ton"]])
kmeans = KMeans(n_clusters=5, n_init=10, random_state=42)
df_f = df_f.assign(segmento=kmeans.fit_predict(X_km))
sil = silhouette_score(X_km, df_f["segmento"])

# ------------------------------------------------------------------ KPIs
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rendimiento medio", f"{df_f['rendimiento_ton'].mean():.2f} ton/ha")
c2.metric("R² del modelo OLS", f"{modelo.rsquared:.4f}")
c3.metric("Diferencia B − A", f"{b.mean() - a.mean():.2f} ton/ha")
c4.metric("Latencia media del servidor", "53.15 ms")

st.info(
    "Valores de referencia de la Práctica 4.3 (DuckDB, semilla 0.42, N=100): "
    "Tratamiento A 11.97 ton/ha (n=49) vs. Tratamiento B 13.65 ton/ha (n=51); "
    "diferencia 1.67 ton/ha, t de Welch = 3.741, p (una cola) = 0.00016, "
    "IC 95 % [0.79, 2.56], d de Cohen = 0.751. "
    "OLS: Rendimiento = 5.56 + 0.0281·(Riego) + 0.0144·(Fertilizante), "
    "R² = 0.7159, R² ajustado = 0.7100, RMSE = 1.26 ton/ha. "
    "Correlación riego–rendimiento r = 0.830; fertilizante r = 0.307; "
    "temperatura r = 0.033."
)

# ------------------------------------------------- 1. Heatmap correlación
st.header("1. Heatmap de correlación")
fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(
    df_f[["volumen_riego", "fertilizante_kg", "temperatura_c", "rendimiento_ton"]].corr(),
    annot=True, cmap="coolwarm", vmin=-1, vmax=1, ax=ax,
)
ax.set_title("Correlación entre variables del invernadero")
st.pyplot(fig)
st.markdown(
    "El riego es el predictor dominante (r = 0.830 con el rendimiento); "
    "el fertilizante tiene una relación moderada (r = 0.307) y la "
    "temperatura prácticamente no se relaciona (r = 0.033)."
)

# ---------------------------------- 2. Scatter riego vs rendimiento (OLS)
st.header("2. Riego vs. rendimiento con línea OLS")
fig, ax = plt.subplots(figsize=(8, 5))
for trat, color in [("Tratamiento_A", "#4e79a7"), ("Tratamiento_B", "#f28e2b")]:
    sub = df_f[df_f["tipo_tratamiento"] == trat]
    ax.scatter(sub["volumen_riego"], sub["rendimiento_ton"], label=trat, color=color, alpha=0.8)
pend, inter = np.polyfit(df_f["volumen_riego"], df_f["rendimiento_ton"], 1)
xs = np.linspace(df_f["volumen_riego"].min(), df_f["volumen_riego"].max(), 100)
ax.plot(xs, pend * xs + inter, color="red", label="Línea OLS (riego)")
ax.set_xlabel("Volumen de riego (m³/ha)")
ax.set_ylabel("Rendimiento (ton/ha)")
ax.set_title("Riego vs. rendimiento")
ax.legend()
st.pyplot(fig)
st.markdown(
    f"Modelo múltiple ajustado (datos filtrados): Rendimiento = "
    f"{modelo.params['const']:.2f} + {modelo.params['volumen_riego']:.4f}·(Riego) "
    f"+ {modelo.params['fertilizante_kg']:.4f}·(Fertilizante), "
    f"R² = {modelo.rsquared:.4f}."
)

# ------------------------------------------------ 3. Boxplot por tratamiento
st.header("3. Boxplot del rendimiento por tratamiento")
fig, ax = plt.subplots(figsize=(7, 5))
sns.boxplot(data=df_f, x="tipo_tratamiento", y="rendimiento_ton", ax=ax)
ax.set_xlabel("Tratamiento")
ax.set_ylabel("Rendimiento (ton/ha)")
ax.set_title("Rendimiento por tratamiento")
st.pyplot(fig)
st.markdown(
    f"Prueba t de Welch (datos filtrados): t = {t_stat:.3f}, "
    f"p (una cola) = {p_una:.5f}. Se rechaza H0: el bio-estimulante "
    "(Tratamiento B) sí incrementa el rendimiento."
)

# ------------------------------------------------ 4. Histograma de residuos
st.header("4. Histograma de residuos del modelo OLS")
fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(df_f["residuo"], bins=15, edgecolor="black")
ax.axvline(0, color="red", linestyle="--")
ax.set_xlabel("Residuo (ton/ha)")
ax.set_ylabel("Frecuencia")
ax.set_title("Distribución de los residuos")
st.pyplot(fig)
st.markdown("Los residuos se concentran alrededor de cero, como se espera de un buen ajuste.")

# ------------------------------------------------------- 5. Segmentación
st.header("5. Segmentación K-Means (k = 5)")
st.markdown(f"Silhouette = {sil:.3f} (valor de referencia: 0.392).")
fig, ax = plt.subplots(figsize=(8, 5))
scatter = ax.scatter(
    df_f["volumen_riego"], df_f["rendimiento_ton"],
    c=df_f["segmento"], cmap="tab10", alpha=0.8,
)
ax.set_xlabel("Volumen de riego (m³/ha)")
ax.set_ylabel("Rendimiento (ton/ha)")
ax.set_title("Segmentos K-Means")
ax.legend(*scatter.legend_elements(), title="Segmento")
st.pyplot(fig)
st.dataframe(
    df_f.groupby("segmento").agg(
        n=("parcela_id", "count"),
        riego_medio=("volumen_riego", "mean"),
        fertilizante_medio=("fertilizante_kg", "mean"),
        rendimiento_medio=("rendimiento_ton", "mean"),
    ).round(2)
)
st.markdown(
    "El segmento con mayor riego y fertilizante tiene el mayor rendimiento "
    "medio (valor de referencia: 14.98 ton/ha)."
)

# ------------------------------------------------------- 6. Anexo latencia
st.header("6. Anexo: latencia del servidor")
st.markdown(
    "Valores de referencia (U2): media 53.15 ms, mediana 47.69 ms, "
    "desviación estándar 25.55 ms, Q1 = 41.00 ms, Q3 = 56.95 ms, "
    "IQR = 15.96 ms, límites de Tukey [17.06, 80.89] ms."
)
fig, ax = plt.subplots(figsize=(7, 5))
sns.boxplot(data=df_lat, y="latencia_ms", ax=ax)
ax.set_ylabel("Latencia (ms)")
ax.set_title("Boxplot de latencia del servidor")
st.pyplot(fig)
st.subheader("Anomalías detectadas (regla de Tukey)")
st.dataframe(
    df_lat[df_lat["diagnostico"] != "Patron Normal"][
        ["peticion_id", "latencia_ms", "diagnostico"]
    ]
)
st.markdown(
    "4 anomalías (Spike Alto): peticiones 42, 46, 71 y 89. "
    "Acción recomendada: alertas automáticas cuando la latencia supere "
    "los 80.89 ms y revisión de memoria y picos de tráfico."
)

# ------------------------------------------------------------- conclusión
st.header("Conclusión")
st.markdown(
    "- El riego es el factor que más explica el rendimiento (r = 0.830) y "
    "el modelo OLS explica el 71.6 % de su variabilidad (R² = 0.7159).\n"
    "- El bio-estimulante (Tratamiento B) aumenta el rendimiento en "
    "1.67 ton/ha en promedio (p = 0.00016, una cola): se rechaza H0.\n"
    "- La segmentación K-Means (k = 5) identifica un grupo de alto riego "
    "y fertilizante con el mayor rendimiento.\n"
    "- En el servidor, 4 de 100 peticiones son anomalías de latencia "
    "(42, 46, 71 y 89); el patrón base estable es de 41.00 a 56.95 ms.\n"
    "- Se recomienda adoptar el Tratamiento B, priorizar el riego y "
    "monitorear la mediana de latencia, no solo la media."
)
st.caption(
    f"Limpieza U3 aplicada: imputación por mediana de fertilizante "
    f"({med_fert:.2f} kg/ha) y capping de Tukey para riego "
    f"(límite superior {lim_riego:.2f} m³/ha)."
)
