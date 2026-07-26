"""Dashboard predictivo de colapso anóxico en piscinas camaroneras.

Aplicación Streamlit para presentación ejecutiva en vivo.

Ejecución local:
    pip install streamlit plotly scikit-learn pandas numpy
    streamlit run app.py

Estructura:
    1. Configuración y paleta corporativa
    2. Datos embebidos y carga cacheada
    3. Modelo Random Forest y métricas cacheadas
    4. Lógica de negocio: traducción de probabilidades a KPIs de producción
    5. Componentes gráficos (Plotly)
    6. Pestaña 1: análisis histórico y KPIs
    7. Pestaña 2: simulador predictivo
"""

# ==========================================================================
# 1. IMPORTACIÓN DE LIBRERÍAS Y CONFIGURACIÓN
# ==========================================================================
import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

st.set_page_config(
    page_title="Centro de control acuícola",
    page_icon="🦐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Identidad visual corporativa -----------------------------------------
PALETA = {
    "tinta": "#1F2A33",
    "neutro": "#98A6B3",
    "suave": "#DDE3E9",
    "azul": "#2F5D7C",
    "verde": "#3F7D6E",
    "ambar": "#C98A2E",
    "acento": "#B23A48",
}

ESCALA_SEMAFORO = [PALETA["verde"], "#8FA33E", PALETA["ambar"], "#C4623A", PALETA["acento"]]

PLANTILLA_EJECUTIVA = go.layout.Template(
    layout=go.Layout(
        font={"family": "Helvetica, Arial, sans-serif", "size": 15,
              "color": PALETA["tinta"]},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=[PALETA["azul"], PALETA["verde"], PALETA["ambar"], PALETA["acento"]],
        margin={"l": 70, "r": 40, "t": 70, "b": 60},
        hoverlabel={"font_size": 14},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        # Despine: solo se dibujan los ejes inferior e izquierdo
        xaxis={"showline": True, "linecolor": PALETA["neutro"], "linewidth": 1,
               "showgrid": False, "zeroline": False, "ticks": "outside",
               "tickcolor": PALETA["neutro"]},
        yaxis={"showline": False, "showgrid": True, "gridcolor": PALETA["suave"],
               "zeroline": False, "ticks": ""},
    )
)

ANIO_CAMPANA = 2025
SEMILLA = 42


def ancho_completo() -> dict:
    """Argumento de ancho compatible con la versión de Streamlit instalada.

    A partir de la versión 1.49 el parámetro use container width quedó
    reemplazado por width igual a stretch.
    """
    try:
        version = tuple(int(parte) for parte in st.__version__.split(".")[:2])
    except ValueError:
        version = (1, 49)
    return {"width": "stretch"} if version >= (1, 49) else {"use_container_width": True}

# ==========================================================================
# 2. DATASET EMBEBIDO Y CARGA CACHEADA
# ==========================================================================
DATOS_CRUDOS = """Fecha Hora DoC OD_Fondo Temp_Sup Temp_Fondo ΔT_Vertical pH_Agua ΔpH_Diario Lluvia_Acum_24h Salinidad Tasa_Consumo Lesiones_Ext Rad_Solar_W/m2 Viento_km/h Presion_hPa Nubosidad_% Target_Diagnostico
11/07 06:00 36 4.5 27.5 27.6 -0.1 7.6 0.4 0 12 100 0 10 15 1012 15 1_Normal
11/07 10:00 36 5.5 28.5 28.2 0.3 7.8 0.4 0 12 100 0 650 18 1013 10 1_Normal
11/07 14:00 36 6.8 30.0 29.5 0.5 8.0 0.4 0 12 100 0 850 16 1011 15 1_Normal
11/07 18:00 36 6.0 29.0 28.8 0.2 7.9 0.4 0 12 100 0 150 12 1011 20 1_Normal
11/07 22:00 36 5.0 28.2 28.0 0.2 7.7 0.4 0 12 100 0 0 10 1012 20 1_Normal
12/07 02:00 37 4.2 27.8 27.8 0.0 7.6 0.5 0 12 100 0 0 12 1011 25 1_Normal
12/07 06:00 37 4.3 27.6 27.5 0.1 7.6 0.5 0 12 100 0 15 10 1012 30 1_Normal
12/07 10:00 37 5.8 29.0 28.5 0.5 7.9 0.5 0 12 100 0 550 12 1011 40 1_Normal
12/07 14:00 37 7.0 30.5 29.8 0.7 8.1 0.5 0 12 100 0 700 15 1010 45 1_Normal
12/07 18:00 37 5.9 29.2 29.0 0.2 8.0 0.5 0 12 100 0 100 10 1010 50 1_Normal
12/07 22:00 37 4.8 28.5 28.2 0.3 7.8 0.5 0 11 100 0 0 15 1009 60 1_Normal
13/07 02:00 38 4.0 28.0 28.0 0.0 7.7 0.7 0 11 98 0 0 18 1007 75 2_Alerta_Ambiental
13/07 06:00 38 3.8 27.8 27.7 0.1 7.6 0.7 0 11 95 0 5 15 1006 80 2_Alerta_Ambiental
13/07 10:00 38 5.0 29.5 28.8 0.7 8.0 0.7 0 11 90 0 350 20 1005 85 2_Alerta_Ambiental
13/07 14:00 38 6.9 30.8 30.0 0.8 8.3 0.7 0 11 85 0 400 22 1004 90 2_Alerta_Ambiental
13/07 18:00 38 5.5 29.5 29.2 0.3 8.1 0.7 0 11 85 0 50 15 1004 90 2_Alerta_Ambiental
13/07 22:00 38 4.3 28.8 28.5 0.3 7.8 0.7 0 11 85 0 0 10 1003 95 2_Alerta_Ambiental
14/07 02:00 39 3.5 28.2 28.2 0.0 7.7 0.8 0 11 85 0 0 5 1002 95 2_Alerta_Ambiental
14/07 06:00 39 3.2 28.0 28.0 0.0 7.6 0.8 0 11 80 0 0 2 1002 100 2_Alerta_Ambiental
14/07 10:00 39 4.8 29.0 28.5 0.5 7.9 0.8 5 11 80 0 150 0 1001 100 3_Estres_Agudo
14/07 14:00 39 5.5 29.5 29.0 0.5 8.2 0.8 25 10.5 75 0 100 0 1001 100 3_Estres_Agudo
14/07 18:00 39 4.2 27.5 28.5 -1.0 7.9 0.8 50 10 75 0 20 2 1000 100 3_Estres_Agudo
14/07 22:00 39 3.5 26.8 28.2 -1.4 7.7 0.8 70 10 70 0 0 0 1000 100 3_Estres_Agudo
15/07 02:00 40 3.0 26.2 28.1 -1.9 7.6 0.9 75 10 70 0 0 0 999 100 4_Estres_Ambiental
15/07 06:00 40 2.8 26.0 28.0 -2.0 7.5 0.9 80 10 70 0 0 0 999 100 4_Estres_Ambiental
15/07 10:00 40 3.2 27.5 28.0 -0.5 7.8 0.9 80 10 0 0 200 15 1001 90 5_Intervencion_Prescriptiva
15/07 14:00 40 4.5 29.5 29.0 0.5 8.3 0.9 80 10 0 0 450 20 1003 70 5_Intervencion_Prescriptiva
15/07 18:00 40 5.0 29.8 29.5 0.3 8.4 0.9 80 10 0 0 150 22 1005 50 5_Intervencion_Prescriptiva
15/07 22:00 40 4.8 29.0 29.0 0.0 8.1 0.9 80 10 0 0 0 18 1007 40 5_Intervencion_Prescriptiva
16/07 06:00 41 4.0 28.5 28.5 0.0 7.8 0.6 0 10 50 0 20 15 1010 20 1_Normal
"""

COLUMNAS = [
    "Fecha", "Hora", "DoC [días]", "OD Fondo [mg/L]", "Temp Sup [°C]",
    "Temp Fondo [°C]", "ΔT Vertical [°C]", "pH Agua", "ΔpH Diario",
    "Lluvia Acum 24h [mm]", "Salinidad [ppt]", "Tasa Consumo [%]",
    "Lesiones Ext [0=No, 1=Si]", "Rad Solar [W/m2]", "Viento [km/h]",
    "Presion [hPa]", "Nubosidad [%]", "Target Diagnostico",
]

NOMBRES_CORTOS = {
    "OD Fondo [mg/L]": "OD fondo",
    "Temp Sup [°C]": "Temp. superficie",
    "Temp Fondo [°C]": "Temp. fondo",
    "ΔT Vertical [°C]": "ΔT vertical",
    "pH Agua": "pH del agua",
    "ΔpH Diario": "ΔpH diario",
    "Lluvia Acum 24h [mm]": "Lluvia 24 h",
    "Salinidad [ppt]": "Salinidad",
    "Tasa Consumo [%]": "Tasa de consumo",
    "Lesiones Ext [0=No, 1=Si]": "Lesiones externas",
    "Rad Solar [W/m2]": "Radiación solar",
    "Viento [km/h]": "Viento",
    "Presion [hPa]": "Presión atmosférica",
    "Nubosidad [%]": "Nubosidad",
}

# "DoC [días]" queda fuera: es un contador monótono que actúa como índice
# de fila y permitiría al modelo memorizar la secuencia del evento.
PREDICTORES = list(NOMBRES_CORTOS.keys())

NIVEL_RIESGO = {
    "1 Normal": 1,
    "2 Alerta Ambiental": 2,
    "3 Estres Agudo": 3,
    "4 Estres Ambiental": 4,
    "5 Intervencion Prescriptiva": 5,
}

# Traducción de cada estado a lenguaje operativo de producción
LECTURA_OPERATIVA = {
    "1 Normal": ("Operación estable", "Mantener plan de alimentación y aireación nocturna."),
    "2 Alerta Ambiental": ("Vigilancia reforzada", "Adelantar el encendido de aireadores y monitorear OD cada 2 horas."),
    "3 Estres Agudo": ("Estrés confirmado", "Reducir ración 30 % y activar aireación de emergencia."),
    "4 Estres Ambiental": ("Riesgo de colapso", "Suspender alimentación, aireación máxima y recambio parcial de agua."),
    "5 Intervencion Prescriptiva": ("Intervención en curso", "Sostener protocolo correctivo y evaluar cosecha de emergencia."),
}

# Supuestos de producción para convertir riesgo del modelo en KPIs de negocio
SUPUESTOS_PRODUCCION = {
    "biomasa_en_riesgo_t": 18.5,      # Toneladas en la piscina de referencia
    "precio_kg_usd": 5.80,            # Precio de referencia por kilogramo
    "mortalidad_max_pct": 32.0,       # Mortalidad esperada en colapso total
}


@st.cache_data(show_spinner=False)
def cargar_datos() -> pd.DataFrame:
    """Parsea el dataset embebido y construye el índice temporal."""
    df = pd.read_csv(
        io.StringIO(DATOS_CRUDOS), sep=r"\s+", skiprows=1, names=COLUMNAS
    )

    # Sin guiones bajos en ningún texto visible del reporte
    df["Target Diagnostico"] = df["Target Diagnostico"].str.replace(
        "_", " ", regex=False
    )
    df["Marca Temporal"] = pd.to_datetime(
        df["Fecha"] + f"/{ANIO_CAMPANA} " + df["Hora"], format="%d/%m/%Y %H:%M"
    )
    df["Nivel Riesgo"] = df["Target Diagnostico"].map(NIVEL_RIESGO)
    df["Etiqueta Turno"] = df["Marca Temporal"].dt.strftime("%d/%m %H:%M")

    return df.sort_values("Marca Temporal").reset_index(drop=True)


# ==========================================================================
# 3. MODELO Y MÉTRICAS CACHEADAS
# ==========================================================================
def construir_pipeline(usar_oob: bool = True) -> Pipeline:
    """Pipeline imputación + Random Forest calibrado para muestra pequeña."""
    return Pipeline(
        steps=[
            ("imputador", SimpleImputer(strategy="median")),
            (
                "bosque",
                RandomForestClassifier(
                    n_estimators=500,
                    criterion="gini",
                    max_depth=4,
                    max_features="sqrt",
                    class_weight="balanced_subsample",
                    oob_score=usar_oob,
                    n_jobs=-1,
                    random_state=SEMILLA,
                ),
            ),
        ]
    )


@st.cache_resource(show_spinner="Entrenando el modelo predictivo...")
def entrenar_modelo(df: pd.DataFrame) -> dict:
    """Entrena el bosque y calcula las métricas de validación una sola vez.

    Se usa Leave One Out porque con 30 registros y 5 clases un holdout
    simple deja apenas 7 casos de prueba: la métrica sería inestable.
    """
    x = df[PREDICTORES]
    codificador = LabelEncoder()
    y = codificador.fit_transform(df["Target Diagnostico"])

    modelo = construir_pipeline().fit(x, y)

    y_pred_loo = cross_val_predict(
        construir_pipeline(usar_oob=False), x, y, cv=LeaveOneOut()
    )

    return {
        "modelo": modelo,
        "clases": codificador.classes_,
        "x": x,
        "y": y,
        "prediccion_loo": y_pred_loo,
        "exactitud_loo": accuracy_score(y, y_pred_loo),
        "exactitud_oob": modelo.named_steps["bosque"].oob_score_,
        "matriz": confusion_matrix(y, y_pred_loo, labels=np.arange(len(codificador.classes_))),
        "importancias": pd.Series(
            modelo.named_steps["bosque"].feature_importances_, index=PREDICTORES
        ).sort_values(),
    }


# ==========================================================================
# 4. LÓGICA DE NEGOCIO: DEL MODELO A LOS KPI DE PRODUCCIÓN
# ==========================================================================
def calcular_indicadores(probabilidades: np.ndarray, clases: np.ndarray,
                         tasa_consumo: float) -> dict:
    """Convierte la distribución de probabilidad del bosque en KPI operativos.

    - Índice de riesgo: esperanza del nivel de severidad, normalizada a 0-1.
    - Probabilidad de colapso: masa de probabilidad en los estados 4 y 5.
    - Supervivencia estimada: mortalidad máxima escalada por el índice de
      riesgo, según los supuestos de SUPUESTOS_PRODUCCION.
    """
    niveles = np.array([NIVEL_RIESGO[c] for c in clases])
    indice_riesgo = float((probabilidades * (niveles - 1)).sum() / (len(niveles) - 1))

    estados_criticos = np.isin(niveles, [4, 5])
    probabilidad_colapso = float(probabilidades[estados_criticos].sum())

    mortalidad = SUPUESTOS_PRODUCCION["mortalidad_max_pct"] * indice_riesgo
    biomasa_riesgo_t = SUPUESTOS_PRODUCCION["biomasa_en_riesgo_t"] * mortalidad / 100
    valor_riesgo_usd = biomasa_riesgo_t * 1000 * SUPUESTOS_PRODUCCION["precio_kg_usd"]

    return {
        "clase": clases[int(np.argmax(probabilidades))],
        "confianza": float(probabilidades.max()),
        "indice_riesgo": indice_riesgo,
        "probabilidad_colapso": probabilidad_colapso * 100,
        "supervivencia": 100 - mortalidad,
        "tasa_consumo": tasa_consumo,
        "biomasa_riesgo_t": biomasa_riesgo_t,
        "valor_riesgo_usd": valor_riesgo_usd,
    }


def indicadores_de_fila(recurso: dict, df: pd.DataFrame, indice: int) -> dict:
    """Aplica el modelo a un registro histórico y devuelve sus indicadores."""
    fila = df.loc[[indice], PREDICTORES]
    probabilidades = recurso["modelo"].predict_proba(fila)[0]
    return calcular_indicadores(
        probabilidades, recurso["clases"], float(df.loc[indice, "Tasa Consumo [%]"])
    )


def color_de_riesgo(indice_riesgo: float) -> str:
    """Devuelve el color del semáforo corporativo según el nivel de riesgo."""
    tramo = min(int(indice_riesgo * len(ESCALA_SEMAFORO)), len(ESCALA_SEMAFORO) - 1)
    return ESCALA_SEMAFORO[tramo]


# ==========================================================================
# 5. COMPONENTES GRÁFICOS
# ==========================================================================
def grafico_evolucion(df: pd.DataFrame) -> go.Figure:
    """Cronología del evento: lluvia, oxígeno de fondo y diagnóstico."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # Detonante meteorológico como telón de fondo
    fig.add_trace(
        go.Bar(
            x=df["Marca Temporal"], y=df["Lluvia Acum 24h [mm]"],
            name="Lluvia acumulada 24 h",
            marker={"color": PALETA["neutro"], "opacity": 0.30},
            hovertemplate="%{x|%d/%m %H:%M}<br>Lluvia: %{y} mm<extra></extra>",
        ),
        secondary_y=True,
    )

    # Diagnóstico del modelo como área escalonada
    fig.add_trace(
        go.Scatter(
            x=df["Marca Temporal"], y=df["Nivel Riesgo"],
            name="Nivel de riesgo diagnosticado",
            line={"color": PALETA["acento"], "width": 3, "shape": "hv"},
            fill="tozeroy", fillcolor="rgba(178, 58, 72, 0.08)",
            customdata=df["Target Diagnostico"],
            hovertemplate="%{x|%d/%m %H:%M}<br>%{customdata}<extra></extra>",
            yaxis="y3",
        )
    )

    # Variable crítica del cultivo
    fig.add_trace(
        go.Scatter(
            x=df["Marca Temporal"], y=df["OD Fondo [mg/L]"],
            name="Oxígeno disuelto de fondo",
            mode="lines+markers",
            line={"color": PALETA["azul"], "width": 3},
            marker={"size": 8},
            hovertemplate="%{x|%d/%m %H:%M}<br>OD: %{y} mg/L<extra></extra>",
        ),
        secondary_y=False,
    )

    # Umbral crítico de hipoxia
    fig.add_hline(
        y=3.5, line={"color": PALETA["acento"], "width": 1.5, "dash": "dash"},
        annotation_text="Umbral crítico de hipoxia (3.5 mg/L)",
        annotation_position="top left",
        annotation_font={"color": PALETA["acento"], "size": 13},
    )

    # Anotación del punto de colapso
    idx = int(df["OD Fondo [mg/L]"].idxmin())
    fig.add_annotation(
        x=df.loc[idx, "Marca Temporal"], y=df.loc[idx, "OD Fondo [mg/L]"],
        text=f"<b>Punto de colapso</b><br>{df.loc[idx, 'Etiqueta Turno']} · "
             f"OD {df.loc[idx, 'OD Fondo [mg/L]']:.1f} mg/L",
        showarrow=True, arrowhead=2, arrowsize=1.2, arrowwidth=2,
        arrowcolor=PALETA["acento"], ax=-90, ay=-70,
        bgcolor="white", bordercolor=PALETA["acento"], borderwidth=1.5,
        borderpad=6, font={"size": 13, "color": PALETA["tinta"]},
    )

    fig.update_layout(
        template=PLANTILLA_EJECUTIVA,
        title="Cronología del colapso anóxico y diagnóstico del modelo",
        height=520, bargap=0.55, hovermode="x unified",
        # Tercer eje oculto para la escala de diagnóstico
        yaxis3={"overlaying": "y", "side": "right", "range": [0, 6.4],
                "showgrid": False, "showticklabels": False, "visible": False},
    )
    fig.update_yaxes(title_text="Oxígeno disuelto de fondo [mg/L]",
                     range=[0, 8.5], secondary_y=False)
    fig.update_yaxes(title_text="Lluvia acumulada [mm]", showgrid=False,
                     range=[0, df["Lluvia Acum 24h [mm]"].max() * 3.2],
                     secondary_y=True)
    fig.update_xaxes(title_text="Evolución temporal del monitoreo (cada 4 horas)")
    return fig


def grafico_importancias(importancias: pd.Series) -> go.Figure:
    """Importancia de variables con las tres críticas resaltadas."""
    umbral = importancias.nlargest(3).min()
    colores = [
        PALETA["acento"] if valor >= umbral else "rgba(47, 93, 124, 0.45)"
        for valor in importancias.values
    ]

    fig = go.Figure(
        go.Bar(
            x=importancias.values,
            y=[NOMBRES_CORTOS[c] for c in importancias.index],
            orientation="h", marker={"color": colores},
            hovertemplate="%{y}: %{x:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        template=PLANTILLA_EJECUTIVA,
        title="Variables determinantes del colapso",
        height=520, showlegend=False,
        xaxis_title="Importancia relativa (reducción de impureza)",
    )
    fig.update_yaxes(showgrid=False)
    fig.update_xaxes(showgrid=True, gridcolor=PALETA["suave"])
    return fig


def grafico_matriz(matriz: np.ndarray, clases: np.ndarray) -> go.Figure:
    """Matriz de confusión normalizada por estado real."""
    proporcion = matriz / np.clip(matriz.sum(axis=1, keepdims=True), 1, None)
    texto = [[f"{matriz[i, j]}<br>{proporcion[i, j]:.0%}" if matriz[i, j] else ""
              for j in range(matriz.shape[1])] for i in range(matriz.shape[0])]

    fig = go.Figure(
        go.Heatmap(
            z=proporcion, x=list(clases), y=list(clases),
            text=texto, texttemplate="%{text}", textfont={"size": 14},
            colorscale=[[0, "#FFFFFF"], [0.5, "#6E93AE"], [1, "#16344A"]],
            showscale=False, xgap=3, ygap=3,
            hovertemplate="Real: %{y}<br>Predicho: %{x}<extra></extra>",
        )
    )
    fig.update_layout(
        template=PLANTILLA_EJECUTIVA,
        title="Matriz de confusión · validación Leave One Out",
        height=520,
        xaxis_title="Diagnóstico del modelo",
        yaxis_title="Estado real del ecosistema",
    )
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def grafico_velocimetro(indicadores: dict) -> go.Figure:
    """Velocímetro con la probabilidad de colapso del escenario simulado."""
    valor = indicadores["probabilidad_colapso"]

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=valor,
            number={"suffix": " %", "font": {"size": 54,
                                             "color": color_de_riesgo(indicadores["indice_riesgo"])}},
            title={"text": "<b>Probabilidad de colapso</b>", "font": {"size": 18}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1,
                         "tickcolor": PALETA["neutro"]},
                "bar": {"color": color_de_riesgo(indicadores["indice_riesgo"]),
                        "thickness": 0.72},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 20], "color": "rgba(63, 125, 110, 0.18)"},
                    {"range": [20, 45], "color": "rgba(201, 138, 46, 0.16)"},
                    {"range": [45, 70], "color": "rgba(196, 98, 58, 0.18)"},
                    {"range": [70, 100], "color": "rgba(178, 58, 72, 0.22)"},
                ],
                "threshold": {"line": {"color": PALETA["tinta"], "width": 3},
                              "thickness": 0.85, "value": 45},
            },
        )
    )
    fig.update_layout(template=PLANTILLA_EJECUTIVA, height=330,
                      margin={"l": 30, "r": 30, "t": 60, "b": 10})
    return fig


def grafico_distribucion(probabilidades: np.ndarray, clases: np.ndarray) -> go.Figure:
    """Distribución de probabilidad entre los cinco estados del ecosistema."""
    colores = [ESCALA_SEMAFORO[NIVEL_RIESGO[c] - 1] for c in clases]

    fig = go.Figure(
        go.Bar(
            x=probabilidades * 100, y=list(clases), orientation="h",
            marker={"color": colores},
            text=[f"{p * 100:.1f} %" for p in probabilidades],
            textposition="outside", textfont={"size": 14},
            hovertemplate="%{y}: %{x:.1f} %<extra></extra>",
        )
    )
    fig.update_layout(
        template=PLANTILLA_EJECUTIVA,
        title="Distribución de probabilidad por estado",
        height=330, showlegend=False,
        xaxis_title="Probabilidad asignada por el bosque [%]",
        margin={"l": 30, "r": 40, "t": 60, "b": 50},
    )
    fig.update_xaxes(range=[0, 112])
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


# ==========================================================================
# 6. FILA DE KPI REUTILIZABLE
# ==========================================================================
def fila_kpis(actual: dict, previo: dict, exactitud: float, etiqueta_delta: str) -> None:
    """Dibuja la fila superior de métricas operativas con variación relativa."""
    col1, col2, col3, col4 = st.columns(4)

    delta_sup = actual["supervivencia"] - previo["supervivencia"]
    col1.metric(
        "Probabilidad de supervivencia",
        f"{actual['supervivencia']:.1f} %",
        f"{delta_sup:+.1f} % {etiqueta_delta}",
    )

    delta_consumo = actual["tasa_consumo"] - previo["tasa_consumo"]
    col2.metric(
        "Tasa de consumo de alimento",
        f"{actual['tasa_consumo']:.0f} %",
        f"{delta_consumo:+.0f} % {etiqueta_delta}",
    )

    delta_riesgo = actual["probabilidad_colapso"] - previo["probabilidad_colapso"]
    col3.metric(
        "Riesgo de pérdida de biomasa",
        f"{actual['probabilidad_colapso']:.1f} %",
        f"{delta_riesgo:+.1f} % {etiqueta_delta}",
        delta_color="inverse",  # Más riesgo se muestra en rojo
    )

    col4.metric(
        "Precisión del modelo",
        f"{exactitud * 100:.1f} %",
        "validación Leave One Out",
        delta_color="off",
    )

    st.caption(
        f"Biomasa expuesta: {actual['biomasa_riesgo_t']:.2f} t · "
        f"valor en riesgo estimado: USD {actual['valor_riesgo_usd']:,.0f} · "
        f"supuestos de producción: {SUPUESTOS_PRODUCCION['biomasa_en_riesgo_t']} t "
        f"a USD {SUPUESTOS_PRODUCCION['precio_kg_usd']:.2f} por kilogramo"
    )


# ==========================================================================
# 7. APLICACIÓN
# ==========================================================================
df = cargar_datos()
recurso = entrenar_modelo(df)

st.title("Centro de control predictivo · piscina P 14")
st.markdown(
    f"<p style='color:{PALETA['neutro']}; font-size:1.05rem; margin-top:-0.6rem;'>"
    "Diagnóstico de estrés ambiental en tiempo real a partir de variables "
    "físico químicas y meteorológicas</p>",
    unsafe_allow_html=True,
)

# --- Barra lateral: controles del simulador -------------------------------
st.sidebar.header("Simulador de escenarios")
st.sidebar.caption("Los controles alimentan la pestaña Simulador Predictivo.")

etiquetas_turno = df["Etiqueta Turno"].tolist()
turno_base = st.sidebar.selectbox(
    "Turno base de referencia", etiquetas_turno,
    index=len(etiquetas_turno) - 1,
    help="Define el resto de variables no ajustables del escenario.",
)
idx_base = etiquetas_turno.index(turno_base)
fila_base = df.loc[idx_base]

st.sidebar.divider()
od_fondo = st.sidebar.slider(
    "Oxígeno disuelto de fondo [mg/L]", 0.5, 9.0,
    float(fila_base["OD Fondo [mg/L]"]), 0.1,
)
temp_sup = st.sidebar.slider(
    "Temperatura de superficie [°C]", 22.0, 34.0,
    float(fila_base["Temp Sup [°C]"]), 0.1,
)
delta_ph = st.sidebar.slider(
    "ΔpH diario [unidades]", 0.0, 1.6,
    float(fila_base["ΔpH Diario"]), 0.05,
)
lluvia = st.sidebar.slider(
    "Lluvia acumulada 24 h [mm]", 0, 160,
    int(fila_base["Lluvia Acum 24h [mm]"]), 5,
)

# Escenario simulado: parte del turno base y sobrescribe lo que el panel mueve
escenario = fila_base[PREDICTORES].astype(float).copy()
escenario["OD Fondo [mg/L]"] = od_fondo
escenario["Temp Sup [°C]"] = temp_sup
escenario["ΔpH Diario"] = delta_ph
escenario["Lluvia Acum 24h [mm]"] = lluvia
# Coherencia física: la estratificación se recalcula con la nueva superficie
escenario["ΔT Vertical [°C]"] = temp_sup - float(fila_base["Temp Fondo [°C]"])

probabilidades = recurso["modelo"].predict_proba(
    pd.DataFrame([escenario], columns=PREDICTORES)
)[0]
indicadores_sim = calcular_indicadores(
    probabilidades, recurso["clases"], float(fila_base["Tasa Consumo [%]"])
)
indicadores_base = indicadores_de_fila(recurso, df, idx_base)

pestana_historico, pestana_simulador = st.tabs(
    ["Análisis histórico y KPI", "Simulador predictivo"]
)

# --- Pestaña 1: análisis histórico ----------------------------------------
with pestana_historico:
    ultimo, anterior = len(df) - 1, len(df) - 2
    fila_kpis(
        indicadores_de_fila(recurso, df, ultimo),
        indicadores_de_fila(recurso, df, anterior),
        recurso["exactitud_loo"],
        "vs turno anterior",
    )

    st.divider()
    st.plotly_chart(grafico_evolucion(df), **ancho_completo())

    col_izq, col_der = st.columns(2)
    with col_izq:
        st.plotly_chart(grafico_importancias(recurso["importancias"]),
                        **ancho_completo())
    with col_der:
        st.plotly_chart(grafico_matriz(recurso["matriz"], recurso["clases"]),
                        **ancho_completo())

    with st.expander("Registro de monitoreo completo (30 lecturas cada 4 horas)"):
        st.dataframe(
            df.drop(columns=["Marca Temporal", "Nivel Riesgo"]),
            hide_index=True, **ancho_completo(),
        )
        st.caption(
            "Precisión validada con Leave One Out: "
            f"{recurso['exactitud_loo'] * 100:.1f} % · "
            f"precisión interna out of bag: {recurso['exactitud_oob'] * 100:.1f} %. "
            "La variable DoC se excluye del modelo por ser un contador temporal."
        )

# --- Pestaña 2: simulador -------------------------------------------------
with pestana_simulador:
    fila_kpis(
        indicadores_sim, indicadores_base, recurso["exactitud_loo"],
        "vs turno base",
    )

    st.divider()
    col_gauge, col_dist = st.columns([1, 1.25])
    with col_gauge:
        st.plotly_chart(grafico_velocimetro(indicadores_sim),
                        **ancho_completo())
    with col_dist:
        st.plotly_chart(grafico_distribucion(probabilidades, recurso["clases"]),
                        **ancho_completo())

    titular, accion = LECTURA_OPERATIVA[indicadores_sim["clase"]]
    mensaje = (
        f"**Diagnóstico: {indicadores_sim['clase']} · {titular}**  \n"
        f"Confianza del modelo: {indicadores_sim['confianza'] * 100:.1f} %  \n"
        f"Acción recomendada: {accion}"
    )
    # El color del aviso sigue al estado diagnosticado para que nunca
    # contradiga al titular mostrado en pantalla
    nivel_diagnosticado = NIVEL_RIESGO[indicadores_sim["clase"]]
    if nivel_diagnosticado == 1:
        st.success(mensaje)
    elif nivel_diagnosticado in (2, 3):
        st.warning(mensaje)
    else:
        st.error(mensaje)

    st.progress(
        min(indicadores_sim["indice_riesgo"], 1.0),
        text=f"Índice de severidad del ecosistema: "
             f"{indicadores_sim['indice_riesgo'] * 100:.0f} sobre 100",
    )

    with st.expander("Vector de entrada enviado al modelo"):
        st.dataframe(
            pd.DataFrame(
                {"Variable": [NOMBRES_CORTOS[c] for c in PREDICTORES],
                 "Valor del escenario": escenario.values,
                 "Valor del turno base": fila_base[PREDICTORES].astype(float).values}
            ),
            hide_index=True, **ancho_completo(),
        )
