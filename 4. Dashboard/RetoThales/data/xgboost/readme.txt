1. xgb_model_booster.joblib

Modelo XGBoost entrenado.

Se carga así: booster = joblib.load(...)

Necesario para generar predicciones nuevas.

2. scores_xgb_all.csv

Predicciones XGBoost ya calculadas (train + test).

Columnas: fecha (ds), celda, categoría, score.

Útil para: mapas de riesgo, top-K hotspots, gráficas temporales.

3. cell_coordinates.csv

Latitud y longitud de cada celda H3.

Sirve para dibujar puntos en el mapa.

4. cell_h3_centroids.csv

Centroides geométricos de cada hexágono H3.

Se usa para renderizar hexágonos/polígonos en el mapa.

5. cell_clusters.csv

Asignación cell_id → cluster_id.

Permite filtrar por zonas o colorear clusters en dashboard.

6. delitos_historicos.csv

Eventos reales de delitos con lat/lon y fecha.

Se usa para mostrar puntos rojos en el mapa (histórico)