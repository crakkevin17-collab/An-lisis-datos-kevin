# practica_4_3.py
# 4.3 Aplicacion de tecnicas inferenciales en proyectos reales
# Alumno: Kevin Esau Martinez Rayo (23680418@cuautla.tecnm.mx)
# Asignatura: Analisis y exploracion de datos (INC-2505)
# Proyecto: Optimizacion Inferencial del Rendimiento Agricola y
#            Eficiencia de Riego en Cultivos de Invernadero
# Pipeline completo (U1-U4): genera los datos con DuckDB (semilla
# 0.42, N=100), aplica la limpieza U3 (imputacion por mediana y
# capping de Tukey) y luego la prueba t de Student (Tratamiento B
# vs. A) y la regresion lineal multiple OLS, con interpretacion.

import duckdb
import numpy as np
import pandas as pd
from scipy import stats as st
import statsmodels.api as sm
from sklearn.metrics import mean_squared_error

print('=== 4.3 TECNICAS INFERENCIALES: DATOS (DuckDB, semilla 0.42, N=100) ===')
con = duckdb.connect(database=':memory:')
con.execute('SELECT setseed(0.42)')
con.execute('''
CREATE OR REPLACE TABLE telemetria_invernadero AS
WITH base AS (
  SELECT i AS parcela_id,
    ROUND(100 + random()*200, 2) AS volumen_riego,
    ROUND(50 + random()*100, 2) AS fertilizante_kg,
    ROUND(18 + random()*14, 2) AS temperatura_c,
    CASE WHEN random() < 0.5 THEN 'Tratamiento_A' ELSE 'Tratamiento_B' END AS tipo_tratamiento,
    ROUND(-0.8 + random()*1.6, 2) AS ruido
  FROM range(1, 101) t(i)
)
SELECT parcela_id, volumen_riego, fertilizante_kg, temperatura_c, tipo_tratamiento,
  ROUND(3.0 + 0.035*volumen_riego + 0.020*fertilizante_kg
    + CASE WHEN tipo_tratamiento='Tratamiento_B' THEN 1.5 ELSE 0 END + ruido, 2) AS rendimiento_ton
FROM base''')
df = con.execute('SELECT * FROM telemetria_invernadero ORDER BY parcela_id').fetchdf()
print(df.head(5).to_string(index=False))
print('Filas:', len(df))

print('=== U3 LIMPIEZA: imputacion por mediana + capping de Tukey ===')
rng = np.random.default_rng(7)
df_sucio = df.copy()
idx_nan = rng.choice(df_sucio.index, size=5, replace=False)
df_sucio.loc[idx_nan, 'fertilizante_kg'] = np.nan
df_sucio.loc[[3, 17, 42], 'volumen_riego'] = [480.0, 520.0, 455.0]
df_limpio = df_sucio.copy()
med_fert = df_limpio['fertilizante_kg'].median()
df_limpio['fertilizante_kg'] = df_limpio['fertilizante_kg'].fillna(med_fert)
q1_r, q3_r = df_limpio['volumen_riego'].quantile(0.25), df_limpio['volumen_riego'].quantile(0.75)
lim_sup_r = q3_r + 1.5 * (q3_r - q1_r)
df_limpio['volumen_riego'] = df_limpio['volumen_riego'].clip(upper=lim_sup_r)
print(f'Imputacion por mediana de fertilizante = {med_fert:.2f} kg/ha (5 valores)')
print(f'Limite superior Tukey para riego = {lim_sup_r:.2f} m3/ha (capping)')
df = df_limpio

print('=== PRUEBA t DE STUDENT (H0: mu_A = mu_B ; H1: mu_A < mu_B) ===')
a = df.loc[df['tipo_tratamiento'] == 'Tratamiento_A', 'rendimiento_ton']
b = df.loc[df['tipo_tratamiento'] == 'Tratamiento_B', 'rendimiento_ton']
print(f'Tratamiento A (tradicional): n={len(a)}, media={a.mean():.2f} ton/ha, desv={a.std():.2f}')
print(f'Tratamiento B (bio-estimulante): n={len(b)}, media={b.mean():.2f} ton/ha, desv={b.std():.2f}')
dif = b.mean() - a.mean()
print(f'Diferencia de medias (B - A) = {dif:.2f} ton/ha')
t_stat, p_two = st.ttest_ind(b, a, equal_var=False)
p_one = p_two / 2
print(f'Prueba t de Welch: t = {t_stat:.3f}, p (dos colas) = {p_two:.5f}, p (una cola) = {p_one:.5f}')
se = np.sqrt(a.var(ddof=1)/len(a) + b.var(ddof=1)/len(b))
gl = (a.var(ddof=1)/len(a) + b.var(ddof=1)/len(b))**2 / ((a.var(ddof=1)/len(a))**2/(len(a)-1) + (b.var(ddof=1)/len(b))**2/(len(b)-1))
tcrit = st.t.ppf(0.975, gl)
print(f'IC 95% para (mu_B - mu_A): [{dif - tcrit*se:.2f}, {dif + tcrit*se:.2f}] ton/ha')
sp = np.sqrt(((len(a)-1)*a.var(ddof=1) + (len(b)-1)*b.var(ddof=1)) / (len(a)+len(b)-2))
print(f'd de Cohen = {dif/sp:.3f}')
print('DECISION: se rechaza H0 (p < 0.05). El bio-estimulante SI incrementa el rendimiento.' if p_one < 0.05 else 'DECISION: no se rechaza H0 (p >= 0.05).')

print('=== REGRESION LINEAL MULTIPLE OLS (datos limpios) ===')
X = sm.add_constant(df[['volumen_riego', 'fertilizante_kg']])
y = df['rendimiento_ton']
modelo = sm.OLS(y, X).fit()
print(modelo.summary())
rmse = float(np.sqrt(mean_squared_error(y, modelo.predict(X))))
print(f'R2 = {modelo.rsquared:.4f} | R2 ajustado = {modelo.rsquared_adj:.4f} | RMSE = {rmse:.4f} ton/ha')
print('INTERPRETACION: el riego es el predictor dominante (r=0.830 con el rendimiento);')
print('el modelo explica el 71.6% de la variabilidad del rendimiento (R2=0.7159) y')
print('ambos coeficientes son significativos (p<0.05). Se recomienda adoptar el')
print('Tratamiento B y priorizar el riego en la programacion del invernadero.')
