"""
Calibración de la demanda con la Encuesta Origen-Destino en Hogares de la ZMVM 2017
(INEGI). Comentario C del asesor; ver README.md, Sección 19.

La afluencia del portal de datos abiertos solo trae ENTRADAS POR DÍA y estación: no dice
a qué hora entra la gente ni a dónde va. La EOD 2017 sí lo dice para una muestra
expandida: la tabla de transporte (ttransporte) registra, para cada tramo de viaje hecho
en Metro, la estación donde la persona subió (p5_17_1c) y la estación donde bajó
(p5_17_2c). Como los transbordos dentro del Metro no salen de la red, cada tramo en Metro
es exactamente un viaje estación de entrada -> estación de salida.

Este script produce dos tablas que usa generador_sintetico_horario.py:
  1. datos_procesados/eod2017_perfil_horario.csv
     Fracción de las entradas diarias de cada estación que ocurre en cada hora (5-23),
     por tipo de día. Suma 1 por estación y tipo de día.
  2. datos_procesados/eod2017_prob_destino.csv
     Probabilidad de que un viaje que entra en la estación o a la hora h salga en la
     estación d, por tipo de día. Suma 1 por (tipo de día, hora, origen).
y un reporte de validación contra la afluencia observada.

Hora del viaje en Metro: la EOD da la hora de inicio del VIAJE (tviaje, p5_9) y la
duración y el orden de cada tramo (ttransporte, p5_16 y p5_16_1). La hora de entrada al
Metro es la de inicio del viaje más la duración de los tramos anteriores (p. ej. el
microbús hasta la estación).

Tipo de día: la EOD encuestó viajes entre semana (p5_3 = 1) y en sábado (p5_3 = 2), no
en domingo. Los fines de semana y festivos usan el patrón del sábado (limitación).

Escasez de la muestra: hay ~40 mil tramos en Metro entre semana repartidos en 163
estaciones x 19 horas x 162 destinos. Cada probabilidad se encoge (suavizado bayesiano con
pseudoconteos) hacia la de un nivel más agregado:
  p(d | o, h)  ->  p(d | o, periodo)  ->  p(d | o)  ->  p(d)  (participación global)
  perfil(o, h) ->  perfil global(h)
El peso de cada nivel es el número de tramos MUESTRALES (no expandidos), así que una
celda con pocos encuestados se parece a su nivel agregado y una con muchos a sí misma.
"""
import os
import re
import unicodedata

import numpy as np
import pandas as pd
import networkx as nx

from parametros_red import limpiar_estacion

DIRECTORIO_EOD = "datos_crudos/eod_2017/extraido"
ARCHIVO_TRANSPORTE = f"{DIRECTORIO_EOD}/ttransporte_eod2017/conjunto_de_datos/ttransporte.csv"
ARCHIVO_VIAJE = f"{DIRECTORIO_EOD}/tviaje_eod2017/conjunto_de_datos/tviaje.csv"
ARCHIVO_CATALOGO = f"{DIRECTORIO_EOD}/ttransporte_eod2017/catalogos/p5_17_1c.csv"
URL_EOD = "https://www.inegi.org.mx/contenidos/programas/eod/2017/datosabiertos/eod_2017_csv.zip"

SALIDA_PERFIL = "datos_procesados/eod2017_perfil_horario.csv"
SALIDA_DESTINO = "datos_procesados/eod2017_prob_destino.csv"
SALIDA_VALIDACION = "datos_procesados/eod2017_validacion_estaciones.csv"

MEDIO_METRO = "05"
TIPO_DIA_EOD = {"1": "entre_semana", "2": "sabado"}
HORAS_OPERACION = list(range(5, 24))
PERIODOS = {h: ("madrugada_manana" if h <= 9 else "mediodia" if h <= 15 else "tarde" if h <= 20 else "noche")
            for h in HORAS_OPERACION}

# Pseudoconteos del suavizado (en tramos muestrales). Supuestos fijados antes de generar
# datos con ellos (2026-12-12).
K_PERFIL = 30          # perfil horario de la estación -> perfil global
K_HORA = 10            # p(d | o, h) -> p(d | o, periodo)
K_PERIODO = 10         # p(d | o, periodo) -> p(d | o)
K_ORIGEN = 20          # p(d | o) -> p(d)
PROBABILIDAD_MINIMA = 1e-5   # se descartan destinos con menos y se renormaliza

# Nombres del catálogo de la EOD que no coinciden (tras normalizar acentos y signos) con
# los de la gráfica GTFS. Azcapotzalco (L6) se llama hoy UAM Azcapotzalco.
ALIAS_EOD = {
    "003": "Boulevard Puerto Aéreo",
    "034": "Periférico Oriente",
    "069": "Deportivo 18 de Marzo",
    "111": "Deportivo 18 de Marzo",
    "070": "Viveros y  Derechos Humanos",
    "080": "Niños Héroes y  Poder Judicial CDMX",
    "081": "Etiopía y Plaza de la Transparencia",
    "109": "Ferrería y Arena Ciudad de México",
    "110": "UAM Azcapotzalco",
    "114": "La Villa y Basílica",
    "144": "Garibaldi y Lagunilla",
    "180": "Garibaldi y Lagunilla",
    "152": "UAM-I",
    "159": "Mixiuhca",
    "179": "Ecatepec",
    "186": "Nezahualcóyotl",
}


def normalizar(texto):
    texto = unicodedata.normalize("NFKD", str(texto).upper())
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    return re.sub(r"[^A-Z0-9]", "", texto)


def mapa_estaciones(G):
    """Código de estación de Metro de la EOD -> nombre de la estación en la gráfica."""
    nombres = sorted(set(nx.get_node_attributes(G, "nombre").values()))
    por_normalizado = {normalizar(n): n for n in nombres}
    catalogo = pd.read_csv(ARCHIVO_CATALOGO, dtype=str)
    catalogo = catalogo[catalogo["tras"] == MEDIO_METRO]
    mapa = {}
    for fila in catalogo.itertuples():
        if fila.est in ALIAS_EOD:
            mapa[fila.est] = ALIAS_EOD[fila.est]
        elif normalizar(fila.descrip) in por_normalizado:
            mapa[fila.est] = por_normalizado[normalizar(fila.descrip)]
    sin_codigo = sorted(set(nombres) - set(mapa.values()))
    if sin_codigo:
        print(f"   AVISO: estaciones de la gráfica sin código en la EOD: {sin_codigo}")
    return mapa


def minutos(horas, mins):
    h = pd.to_numeric(horas, errors="coerce")
    m = pd.to_numeric(mins, errors="coerce")
    return (h.where(h != 99) * 60 + m.where(m != 99))


def cargar_tramos_metro(mapa):
    """Un registro por tramo de viaje en Metro con estación de entrada y salida conocidas."""
    if not os.path.exists(ARCHIVO_TRANSPORTE):
        raise SystemExit(f"No se encontró {ARCHIVO_TRANSPORTE}. Descarga {URL_EOD} y descomprímelo en {DIRECTORIO_EOD}/")
    transporte = pd.read_csv(ARCHIVO_TRANSPORTE, dtype=str)
    viajes = pd.read_csv(ARCHIVO_VIAJE, dtype=str, usecols=["id_via", "p5_9_1", "p5_9_2"])

    # Hora de entrada al Metro = inicio del viaje + duración de los tramos anteriores.
    transporte["orden"] = pd.to_numeric(transporte["p5_16"], errors="coerce")
    transporte["duracion_min"] = minutos(transporte["p5_16_1_1"], transporte["p5_16_1_2"])
    # Duración desconocida: mediana del medio de transporte.
    transporte["duracion_min"] = transporte["duracion_min"].fillna(
        transporte.groupby("p5_14")["duracion_min"].transform("median"))
    transporte = transporte.sort_values(["id_via", "orden"])
    transporte["previo_min"] = (transporte.groupby("id_via")["duracion_min"].cumsum() - transporte["duracion_min"])

    metro = transporte[transporte["p5_14"] == MEDIO_METRO].merge(viajes, on="id_via", how="left")
    metro["inicio_min"] = minutos(metro["p5_9_1"], metro["p5_9_2"])
    metro["hora"] = ((metro["inicio_min"] + metro["previo_min"]) // 60 % 24)
    metro["origen"] = metro["p5_17_1c"].map(mapa)
    metro["destino"] = metro["p5_17_2c"].map(mapa)
    metro["tipo_dia"] = metro["p5_3"].map(TIPO_DIA_EOD)
    metro["factor"] = pd.to_numeric(metro["factor"], errors="coerce")

    total = len(metro)
    metro = metro.dropna(subset=["origen", "destino", "hora", "tipo_dia", "factor"])
    metro = metro[(metro["origen"] != metro["destino"]) & metro["hora"].isin(HORAS_OPERACION)]
    metro["hora"] = metro["hora"].astype(int)
    print(f"   Tramos en Metro: {total:,}; utilizables (estaciones y hora conocidas, 5-23 h, "
          f"origen != destino): {len(metro):,}")
    print(f"   Por tipo de día: {metro['tipo_dia'].value_counts().to_dict()}")
    return metro[["tipo_dia", "hora", "origen", "destino", "factor"]]


def encoger(fino_w, fino_n, grueso, k):
    """
    Suavizado con pseudoconteos: (n · p_fino + k · p_grueso) / (n + k), con p_fino la
    proporción EXPANDIDA (pesos de la EOD) y n el número de tramos MUESTRALES de la celda.
    fino_w: DataFrame (celda x categoría) de pesos expandidos; fino_n: Series (celda) de
    tramos muestrales; grueso: DataFrame alineado con fino_w de probabilidades agregadas.
    """
    total = fino_w.sum(axis=1)
    p_fino = fino_w.div(total.where(total > 0, 1), axis=0)
    n = fino_n.reindex(fino_w.index).fillna(0).to_numpy()[:, None]
    return (n * p_fino + k * grueso) / (n + k)


def perfil_horario(tramos, estaciones):
    filas = []
    for tipo, grupo in tramos.groupby("tipo_dia"):
        w = grupo.pivot_table(index="origen", columns="hora", values="factor", aggfunc="sum", fill_value=0)
        w = w.reindex(index=estaciones, columns=HORAS_OPERACION, fill_value=0)
        n = grupo.groupby("origen").size()
        global_h = w.sum() / w.values.sum()
        grueso = pd.DataFrame(np.tile(global_h.to_numpy(), (len(w), 1)), index=w.index, columns=w.columns)
        p = encoger(w, n, grueso, K_PERFIL)
        p = p.div(p.sum(axis=1), axis=0)
        largo = p.stack().rename("fraccion").reset_index()
        largo.columns = ["estacion", "hora", "fraccion"]
        largo.insert(0, "tipo_dia", tipo)
        filas.append(largo)
    return pd.concat(filas, ignore_index=True)


def prob_destino(tramos, estaciones):
    filas = []
    destinos = pd.Index(estaciones, name="destino")
    for tipo, grupo in tramos.groupby("tipo_dia"):
        grupo = grupo.assign(periodo=grupo["hora"].map(PERIODOS))

        def pesos(claves):
            return grupo.pivot_table(index=claves, columns="destino", values="factor", aggfunc="sum",
                                     fill_value=0).reindex(columns=destinos, fill_value=0)

        # Nivel 0: participación global de cada destino.
        p_global = pesos(["tipo_dia"]).iloc[0]
        p_global = p_global / p_global.sum()

        # Nivel 1: p(d | o).
        w_o = pesos(["origen"]).reindex(estaciones, fill_value=0)
        grueso = pd.DataFrame(np.tile(p_global.to_numpy(), (len(w_o), 1)), index=w_o.index, columns=destinos)
        p_o = encoger(w_o, grupo.groupby("origen").size(), grueso, K_ORIGEN)

        # Nivel 2: p(d | o, periodo).
        indice_op = pd.MultiIndex.from_product([estaciones, sorted(set(PERIODOS.values()))], names=["origen", "periodo"])
        w_op = pesos(["origen", "periodo"]).reindex(indice_op, fill_value=0)
        p_op = encoger(w_op, grupo.groupby(["origen", "periodo"]).size(),
                       p_o.reindex(indice_op.get_level_values("origen")).set_axis(indice_op), K_PERIODO)

        # Nivel 3: p(d | o, h).
        indice_oh = pd.MultiIndex.from_product([estaciones, HORAS_OPERACION], names=["origen", "hora"])
        w_oh = pesos(["origen", "hora"]).reindex(indice_oh, fill_value=0)
        clave_periodo = pd.MultiIndex.from_arrays([indice_oh.get_level_values("origen"),
                                                   indice_oh.get_level_values("hora").map(PERIODOS)])
        p_oh = encoger(w_oh, grupo.groupby(["origen", "hora"]).size(),
                       p_op.reindex(clave_periodo).set_axis(indice_oh), K_HORA)

        # Nadie viaja a su propia estación; se descartan probabilidades minúsculas.
        valores = p_oh.to_numpy().copy()
        origen_idx = destinos.get_indexer(indice_oh.get_level_values("origen"))
        valores[np.arange(len(valores)), origen_idx] = 0
        valores[valores < PROBABILIDAD_MINIMA] = 0
        valores /= valores.sum(axis=1, keepdims=True)
        p_oh = pd.DataFrame(valores, index=indice_oh, columns=destinos)

        largo = p_oh.stack().rename("probabilidad").reset_index()
        largo = largo[largo["probabilidad"] > 0]
        largo.insert(0, "tipo_dia", tipo)
        filas.append(largo)
    return pd.concat(filas, ignore_index=True)


def validar_contra_afluencia(tramos, archivo_afluencia="afluenciastc_desglosado_01_2026.csv"):
    """Compara la participación de cada estación en las entradas entre semana según la EOD
    2017 con la mediana de días laborales de 2025 de la afluencia. El generador escala con
    la afluencia observada, así que de la EOD solo se toma la forma (hora y destino)."""
    if not os.path.exists(archivo_afluencia):
        return None
    df = pd.read_csv(archivo_afluencia, usecols=["fecha", "estacion", "afluencia"])
    df["estacion"] = df["estacion"].map(limpiar_estacion)
    df["fecha"] = pd.to_datetime(df["fecha"])
    df = df[(df["fecha"].dt.year == 2025) & (df["fecha"].dt.day_of_week < 5)]
    observada = df.groupby(["fecha", "estacion"])["afluencia"].sum().groupby("estacion").median()
    eod = tramos[tramos["tipo_dia"] == "entre_semana"].groupby("origen")["factor"].sum()
    comparacion = pd.DataFrame({"entradas_eod2017": eod, "mediana_laboral_2025": observada}).dropna()
    comparacion["participacion_eod2017"] = comparacion["entradas_eod2017"] / comparacion["entradas_eod2017"].sum()
    comparacion["participacion_2025"] = comparacion["mediana_laboral_2025"] / comparacion["mediana_laboral_2025"].sum()
    return comparacion


if __name__ == "__main__":
    print("Calibrando la demanda con la EOD 2017 (INEGI)...")
    G = nx.read_gexf("grafo_base_metro.gexf")
    mapa = mapa_estaciones(G)
    tramos = cargar_tramos_metro(mapa)
    estaciones = sorted(set(mapa.values()))

    perfil = perfil_horario(tramos, estaciones)
    os.makedirs("datos_procesados", exist_ok=True)
    perfil.to_csv(SALIDA_PERFIL, index=False, encoding="utf-8-sig")
    print(f"   Perfil horario por estación: {SALIDA_PERFIL} ({len(perfil):,} filas)")

    destino = prob_destino(tramos, estaciones)
    destino.to_csv(SALIDA_DESTINO, index=False, encoding="utf-8-sig")
    print(f"   Probabilidad de destino: {SALIDA_DESTINO} ({len(destino):,} filas)")

    for tipo, grupo in tramos.groupby("tipo_dia"):
        por_hora = grupo.groupby("hora")["factor"].sum()
        por_hora = (por_hora / por_hora.sum() * 100).round(1)
        pico = por_hora.idxmax()
        print(f"   Perfil global {tipo}: hora pico {pico}:00 ({por_hora[pico]}% de las entradas); "
              f"6-9 h: {por_hora.loc[6:9].sum():.1f}%, 17-20 h: {por_hora.loc[17:20].sum():.1f}%")

    comparacion = validar_contra_afluencia(tramos)
    if comparacion is not None:
        comparacion.to_csv(SALIDA_VALIDACION, encoding="utf-8-sig")
        r = np.corrcoef(comparacion["participacion_eod2017"], comparacion["participacion_2025"])[0, 1]
        print(f"   Validación: correlación entre la participación de cada estación en las entradas "
              f"laborales (EOD 2017 vs. afluencia 2025): r = {r:.3f} ({len(comparacion)} estaciones). "
              f"Detalle: {SALIDA_VALIDACION}")
