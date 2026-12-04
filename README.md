# ¿Cuánto vale este piso y por qué? — Caso de estudio de XAI (idealista18, Madrid 2018)

Proyecto final de Explainable AI (ICAI, curso 2026/27). Un modelo LightGBM predice el precio de anuncio de pisos en venta en Madrid, y SHAP, LIME y contrafactuales explican esas predicciones para tres tipos de usuario:

- **Compradores:** ¿el precio pedido es razonable? ¿A qué puedo renunciar para encontrar una casa más barata?
- **Vendedores e inversores:** ¿qué mejoras suben el valor?
- **Tasadores y portales:** justificar cada valoración.

## Cómo ejecutarlo

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt

python src/data.py       # descarga y limpieza                       (~1 min)
python src/train.py      # entrena y evalúa el modelo                (~1 min)
python src/explain.py    # SHAP, LIME, contrafactuales               (~5 min)
python src/sanity.py     # sanity checks de las explicaciones        (~10 min)
python src/actions.py    # accionabilidad: modelo mejorado, vendedores y compradores (~3 min)
```

En lugar de los scripts, también se puede abrir directamente [notebooks/proyecto_xai.ipynb](notebooks/proyecto_xai.ipynb) con el kernel de `.venv`. Sigue el [informe](reports/Informe%20Explicabilidad%20en%20Pisos.pdf) con el mismo texto, sus figuras y sus tablas. Ejecuta todo el proceso con las funciones de `src/` (limpieza de datos, entrenamiento, SHAP, LIME, contrafactuales, sanity checks y acciones); tarda unos 25 minutos.

## Estructura

```
src/
  data.py         descarga (Kaggle; GitHub como alternativa), limpieza, distrito, split train/test
  train.py        entrenamiento del LightGBM y evaluación en train y test
  xai_common.py   utilidades compartidas (rutas, nombres legibles, SHAP)
  explain.py      SHAP global y local, importancia por permutación, LIME, contrafactuales y what-if
  sanity.py       aleatorización de etiquetas, borrado, SHAP vs LIME, estabilidad
  actions.py      auditoría de coherencia, modelo mejorado (monótono, sin 10 variables), recomendaciones a vendedores y compradores
notebooks/
  proyecto_xai.ipynb   notebook principal
reports/
  figures/        las figuras del informe
  *.json          métricas y resultados de cada script
  Informe Explicabilidad en Pisos.pdf   el informe
models/           model.joblib (modelo), model_monotono.joblib (modelo mejorado de actions.py)
data/raw, data/processed   se generan con src/data.py
```

## Datos

Fuente: [idealista18](https://github.com/paezha/idealista18) (Rey-Blanco, Arbués, López y Páez), con anuncios de Idealista de 2018 enriquecidos con datos del Catastro.

- `Madrid_Sale` se descarga en CSV desde Kaggle ([`tomstravis/georefrenced-spain-housing`](https://www.kaggle.com/datasets/tomstravis/georefrenced-spain-housing)).
- `Madrid_Polygons` se descarga del repositorio de GitHub. Es un objeto `sf` de R: `pyreadr` no lo lee, así que se usa [`rdata`](https://github.com/vnmabus/rdata).

Pasos de limpieza (`src/data.py`):

1. **Una fila por piso** (`ASSETID`). Cada piso aparece en un solo trimestre, pero 13.829 tienen varios anuncios dentro de ese mismo trimestre. Para esos pisos:
   - Si los anuncios no describen el mismo piso, se quita el piso entero. Se considera así cuando los metros difieren más de un 10 %, cambia el número de habitaciones o de baños, o los anuncios están a más de 500 m entre sí.
   - Si el precio difiere más de un 10 % entre anuncios, también se quita el piso.
   - En el resto de casos se conserva el anuncio más barato.
2. **Columnas quitadas:**
   - `UNITPRICE`: es `PRICE / CONSTRUCTEDAREA`, así que filtra el precio (fuga).
   - `CONSTRUCTIONYEAR`: 59 % de nulos y años imposibles. Se usa en su lugar `CADCONSTRUCTIONYEAR`, del Catastro.
   - `ISPARKINGSPACEINCLUDEDINPRICE`: es idéntica a `HASPARKINGSPACE`.
   - `PARKINGSPACEPRICE`: su codificación no está clara.
3. **Filas quitadas:**
   - Pisos con menos de 10 m² por habitación.
   - Pisos con 0 baños.
   - Pisos a más de 1 km de cualquier distrito de Madrid.
4. **Distrito:** los 135 polígonos de barrios se unen en los 21 distritos oficiales (el código del barrio, `...-079-DD-BBB`, contiene el del distrito) y se cruzan con las coordenadas. Los puntos en huecos entre polígonos se asignan al distrito más cercano, a menos de 1 km.
5. **Train/test 80/20** con `GroupShuffleSplit` por `ASSETID` (semilla 42).

Resultado: **72.744 pisos** (58.195 en train y 14.549 en test).

## Modelo

**LightGBM sobre log(PRICE).** El distrito se codifica con `TargetEncoder`, que usa validación cruzada interna para no filtrar el precio.

Hiperparámetros fijos (en `src/train.py`). Se entrena con train y se evalúa una vez en test. Como referencia (baseline) se entrena una regresión lineal sobre log(PRICE) con las mismas variables:

| | MAPE | Mediana del error | R² (log) |
|---|---|---|---|
| Regresión lineal (test) | 20,4 % | 14,8 % | 0,88 |
| LightGBM (train) | 9,1 % | 6,7 % | 0,97 |
| **LightGBM (test)** | **12,4 %** | **8,8 %** | **0,95** |

**Modelo mejorado** (`src/actions.py`): el mismo LightGBM con restricciones monótonas en las características sí/no y sin las 10 variables con SHAP casi nulo. Error en test: 12,5 %. Ninguna mejora (reformar, ascensor…) ni comparación (con/sin terraza…) baja el precio predicho en más del 0,7 % de los pisos, frente a hasta el 24 % del modelo original.

## Técnicas de XAI

| Tipo | Técnica | Script |
|---|---|---|
| Global | SHAP (importancia, beeswarm, año de construcción, trimestre, mapa de la ubicación), importancia por permutación | `explain.py` |
| Local | SHAP y LIME en 3 pisos elegidos con reglas fijas (lujo, posible sobreprecio, a reformar) | `explain.py` |
| Uso práctico | Contrafactual mínimo y escenarios what-if (reformar, ascensor) | `explain.py` |
| Sanity checks | Aleatorización de etiquetas, fidelidad por borrado de variables, acuerdo SHAP vs LIME, estabilidad de SHAP entre semillas | `sanity.py` |
| Accionabilidad | Auditoría de coherencia y modelo mejorado con antes/después; valor de cada mejora por distrito para vendedores; y, para compradores, ahorro de cada renuncia y del mismo piso trasladado a ubicaciones reales de cada distrito (secciones 6.1–6.3) | `actions.py` |

## Notas

- `ASSETID` es un identificador, no una variable del modelo.
- Quedan nulos en `FLOORCLEAN`, `FLATLOCATIONID` y `CADASTRALQUALITYID`. LightGBM los gestiona solo; LIME necesita rellenarlos con la mediana.
- Pisos gemelos: el 10,6 % de los pisos de test tiene un gemelo (mismo piso con distinto `ASSETID`) en train. En ellos el error es del 7,6 %, frente al 12,9 % en el resto; quitándolos, el MAPE de test pasaría del 12,4 % al 12,6 %.
- Las coordenadas vienen ligeramente desplazadas por los autores del dataset para anonimizar los pisos.
- Librerías externas: LightGBM, scikit-learn, [SHAP](https://github.com/shap/shap) (Lundberg y Lee, 2017), [LIME](https://github.com/marcotcr/lime) (Ribeiro et al., 2016) y geopandas. El sanity check de aleatorización sigue a Adebayo et al. (2018), *Sanity Checks for Saliency Maps*.
