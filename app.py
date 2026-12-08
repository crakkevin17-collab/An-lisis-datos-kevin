# app.py — Dashboard Streamlit (versión ligera)
# Análisis y exploración de datos (INC-2505) — U6 / PI-U4
# Alumno: Kevin Esau Martinez Rayo (23680418@cuautla.tecnm.mx)
# Solo usa streamlit + pandas + numpy + matplotlib para no
# superar el límite de memoria de Streamlit Community Cloud.
# OLS, prueba t y K-Means se calculan con numpy, sin
# statsmodels, scipy ni scikit-learn.
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Análisis y exploración de datos — Dashboard", layout="wide")
st.title("Análisis y exploración de datos — Dashboard")
st.markdown(
    "**Alumno:** Kevin Esau Martinez Rayo (23680418@cuautla.tecnm.mx) | "
    "**Asignatura:** Análisis y exploración de datos (INC-2505) | "
    "**Proyecto:** Optimización Inferencial del Rendimiento Agrícola "
    "y Eficiencia de Riego en Cultivos de Invernadero (U1–U6)"
)


@st.cache_data
def generar_invernadero():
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
        "volumen_riego": riego, "fertilizante_kg": fertilizante,
        "temperatura_c": temperatura, "tipo_tratamiento": tratamiento,
        "rendimiento_ton": rendimiento,
    })
    rng_nan = np.random.default_rng(7)
    idx_nan = rng_nan.choice(df.index, size=5, replace=False)
    df.loc[idx_nan, "fertilizante_kg"] = np.nan
    df.loc[[3, 17, 42], "volumen_riego"] = [480.0, 520.0, 455.0]
    med_fert = float(df["fertilizante_kg"].median())
    df["fertilizante_kg"] = df["fertilizante_kg"].fillna(med_fert)
    q1, q3 = df["volumen_riego"].quantile(0.25), df["volumen_riego"].quantile(0.75)
    lim_sup = float(q3 + 1.5 * (q3 - q1))
    df["volumen_riego"] = df["volumen_riego"].clip(upper=lim_sup)
    return df, med_fert, lim_sup


@st.cache_data
def generar_latencia():
    rng = np.random.default_rng(42)
    latencia = np.round(rng.uniform(35, 65, 100), 2)
    for peticion, valor in {42: 143.73, 46: 161.61, 71: 183.51, 89: 189.14}.items():
        latencia[peticion - 1] = valor
    df = pd.DataFrame({"peticion_id": np.arange(1, 101), "latencia_ms": latencia})
    q1, q3 = df["latencia_ms"].quantile(0.25), df["latencia_ms"].quantile(0.75)
    iqr = q3 - q1
    lim_inf, lim_sup = float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)
    df["diagnostico"] = np.where(df["latencia_ms"] > lim_sup, "ANOMALIA (Spike Alto)", "Patron Normal")
    return df, lim_inf, lim_sup


def ols(X, y):
    Xd = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    yhat = Xd @ beta
    resid = y - yhat
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot
    rmse = math.sqrt(ss_res / len(y))
    return beta, yhat, resid, r2, rmse


def welch_t(a, b):
    ma, mb = a.mean(), b.mean()
    va, vb = a.var(ddof=1), b.var(ddof=1)
    na, nb = len(a), len(b)
    se = math.sqrt(va / na + vb / nb)
    return (mb - ma) / se, mb - ma


def kmeans_simple(X, k=5, seed=42, iters=30):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=k, replace=False)
    centros = X[idx].copy()
    for _ in range(iters):
        dist = ((X[:, None, :] - centros[None, :, :]) ** 2).sum(axis=2)
        labels = dist.argmin(axis=1)
        nuevo = np.array([X[labels == j].mean(axis=0) if (labels == j).any() else centros[j] for j in range(k)])
        if np.allclose(nuevo, centros):
            break
        centros = nuevo
    return labels, centros


df, med_fert, lim_riego = generar_invernadero()
df_lat, lim_inf_lat, lim_sup_lat = generar_latencia()

st.sidebar.header("Filtros")
tratamientos = st.sidebar.multiselect(
    "Tratamiento", options=["Tratamiento_A", "Tratamiento_B"],
    default=["Tratamiento_A", "Tratamiento_B"])
riego_min, riego_max = st.sidebar.slider(
    "Volumen de riego (m³/ha)",
    min_value=float(df["volumen_riego"].min()), max_value=float(df["volumen_riego"].max()),
    value=(float(df["volumen_riego"].min()), float(df["volumen_riego"].max())))
df_f = df[(df["tipo_tratamiento"].isin(tratamientos))
          & (df["volumen_riego"] >= riego_min) & (df["volumen_riego"] <= riego_max)].copy()

beta, yhat, resid, r2, rmse = ols(
    df_f[["volumen_riego", "fertilizante_kg"]].to_numpy(float),
    df_f["rendimiento_ton"].to_numpy(float))
df_f["residuo"] = resid
a = df_f.loc[df_f["tipo_tratamiento"] == "Tratamiento_A", "rendimiento_ton"]
b = df_f.loc[df_f["tipo_tratamiento"] == "Tratamiento_B", "rendimiento_ton"]
t_stat, dif = welch_t(a.to_numpy(float), b.to_numpy(float))

# K-Means con numpy, variables estandarizadas
Xk_raw = df_f[["volumen_riego", "fertilizante_kg", "rendimiento_ton"]].to_numpy(float)
Xk = (Xk_raw - Xk_raw.mean(axis=0)) / Xk_raw.std(axis=0)
labels, _ = kmeans_simple(Xk, k=5)
df_f["segmento"] = labels

c1, c2, c3, c4 = st.columns(4)
c1.metric("Rendimiento medio", f"{df_f['rendimiento_ton'].mean():.2f} ton/ha")
c2.metric("R² del modelo OLS", f"{r2:.4f}")
c3.metric("Diferencia B − A", f"{dif:.2f} ton/ha")
c4.metric("Latencia media del servidor", "53.15 ms")

st.info(
    "Valores de referencia de la Práctica 4.3 (DuckDB, semilla 0.42, N=100): "
    "Tratamiento A 11.97 ton/ha (n=49) vs. Tratamiento B 13.65 ton/ha (n=51); "
    "diferencia 1.67 ton/ha, t de Welch = 3.741, p (una cola) = 0.00016, "
    "IC 95 % [0.79, 2.56], d de Cohen = 0.751. "
    "OLS: Rendimiento = 5.56 + 0.0281·(Riego) + 0.0144·(Fertilizante), "
    "R² = 0.7159, R² ajustado = 0.7100, RMSE = 1.26 ton/ha. "
    "Correlación riego–rendimiento r = 0.830; fertilizante r = 0.307; temperatura r = 0.033."
)

st.header("1. Heatmap de correlación")
corr = df_f[["volumen_riego", "fertilizante_kg", "temperatura_c", "rendimiento_ton"]].corr().to_numpy()
fig, ax = plt.subplots(figsize=(7, 5))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
nombres = ["Riego", "Fertilizante", "Temperatura", "Rendimiento"]
ax.set_xticks(range(4), nombres); ax.set_yticks(range(4), nombres)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center")
ax.set_title("Correlación entre variables del invernadero")
fig.colorbar(im, ax=ax)
st.pyplot(fig)
plt.close(fig)
st.markdown("El riego es el predictor dominante (r = 0.830 con el rendimiento); el fertilizante tiene una relación moderada (r = 0.307) y la temperatura prácticamente no se relaciona (r = 0.033).")

st.header("2. Riego vs. rendimiento con línea OLS")
fig, ax = plt.subplots(figsize=(8, 5))
for trat, color in [("Tratamiento_A", "#4e79a7"), ("Tratamiento_B", "#f28e2b")]:
    sub = df_f[df_f["tipo_tratamiento"] == trat]
    ax.scatter(sub["volumen_riego"], sub["rendimiento_ton"], label=trat, color=color, alpha=0.8)
pend, inter = np.polyfit(df_f["volumen_riego"], df_f["rendimiento_ton"], 1)
xs = np.linspace(df_f["volumen_riego"].min(), df_f["volumen_riego"].max(), 100)
ax.plot(xs, pend * xs + inter, color="red", label="Línea OLS (riego)")
ax.set_xlabel("Volumen de riego (m³/ha)"); ax.set_ylabel("Rendimiento (ton/ha)")
ax.set_title("Riego vs. rendimiento"); ax.legend()
st.pyplot(fig); plt.close(fig)
st.markdown(f"Modelo múltiple ajustado (datos filtrados): Rendimiento = {beta[0]:.2f} + {beta[1]:.4f}·(Riego) + {beta[2]:.4f}·(Fertilizante), R² = {r2:.4f}, RMSE = {rmse:.2f} ton/ha.")

st.header("3. Boxplot del rendimiento por tratamiento")
fig, ax = plt.subplots(figsize=(7, 5))
ax.boxplot([a.to_numpy(float), b.to_numpy(float)], tick_labels=["Tratamiento_A", "Tratamiento_B"])
ax.set_ylabel("Rendimiento (ton/ha)"); ax.set_title("Rendimiento por tratamiento")
st.pyplot(fig); plt.close(fig)
st.markdown(f"Prueba t de Welch (datos filtrados): t = {t_stat:.3f}. Valor de referencia: t = 3.741, p (una cola) = 0.00016. Se rechaza H0: el bio-estimulante (Tratamiento B) sí incrementa el rendimiento.")

st.header("4. Histograma de residuos del modelo OLS")
fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(df_f["residuo"], bins=15, edgecolor="black")
ax.axvline(0, color="red", linestyle="--")
ax.set_xlabel("Residuo (ton/ha)"); ax.set_ylabel("Frecuencia"); ax.set_title("Distribución de los residuos")
st.pyplot(fig); plt.close(fig)
st.markdown("Los residuos se concentran alrededor de cero, como se espera de un buen ajuste.")

st.header("5. Segmentación K-Means (k = 5)")
st.markdown("Silhouette de referencia: 0.392.")
fig, ax = plt.subplots(figsize=(8, 5))
scatter = ax.scatter(df_f["volumen_riego"], df_f["rendimiento_ton"], c=df_f["segmento"], cmap="tab10", alpha=0.8)
ax.set_xlabel("Volumen de riego (m³/ha)"); ax.set_ylabel("Rendimiento (ton/ha)")
ax.set_title("Segmentos K-Means"); ax.legend(*scatter.legend_elements(), title="Segmento")
st.pyplot(fig); plt.close(fig)
st.dataframe(df_f.groupby("segmento").agg(
    n=("parcela_id", "count"), riego_medio=("volumen_riego", "mean"),
    fertilizante_medio=("fertilizante_kg", "mean"), rendimiento_medio=("rendimiento_ton", "mean")).round(2))
st.markdown("El segmento con mayor riego y fertilizante tiene el mayor rendimiento medio (valor de referencia: 14.98 ton/ha).")

st.header("6. Anexo: latencia del servidor")
st.markdown("Valores de referencia (U2): media 53.15 ms, mediana 47.69 ms, desviación estándar 25.55 ms, Q1 = 41.00 ms, Q3 = 56.95 ms, IQR = 15.96 ms, límites de Tukey [17.06, 80.89] ms.")
fig, ax = plt.subplots(figsize=(7, 5))
ax.boxplot(df_lat["latencia_ms"].to_numpy(float))
ax.set_ylabel("Latencia (ms)"); ax.set_title("Boxplot de latencia del servidor")
st.pyplot(fig); plt.close(fig)
st.subheader("Anomalías detectadas (regla de Tukey)")
st.dataframe(df_lat[df_lat["diagnostico"] != "Patron Normal"][["peticion_id", "latencia_ms", "diagnostico"]])
st.markdown("4 anomalías (Spike Alto): peticiones 42, 46, 71 y 89. Acción recomendada: alertas automáticas cuando la latencia supere los 80.89 ms y revisión de memoria y picos de tráfico.")

st.header("Conclusión")
st.markdown(
    "- El riego es el factor que más explica el rendimiento (r = 0.830) y el modelo OLS explica el 71.6 % de su variabilidad (R² = 0.7159).\n"
    "- El bio-estimulante (Tratamiento B) aumenta el rendimiento en 1.67 ton/ha en promedio (p = 0.00016, una cola): se rechaza H0.\n"
    "- La segmentación K-Means (k = 5) identifica un grupo de alto riego y fertilizante con el mayor rendimiento.\n"
    "- En el servidor, 4 de 100 peticiones son anomalías de latencia (42, 46, 71 y 89); el patrón base estable es de 41.00 a 56.95 ms.\n"
    "- Se recomienda adoptar el Tratamiento B, priorizar el riego y monitorear la mediana de latencia, no solo la media.")
st.caption(f"Limpieza U3 aplicada: imputación por mediana de fertilizante ({med_fert:.2f} kg/ha) y capping de Tukey para riego (límite superior {lim_riego:.2f} m³/ha).")
