import os
import re
import argparse
import collections

import pandas as pd
import networkx as nx
import numpy as np
from scipy import sparse

from parametros_red import (linea_de_nodo, misma_linea, tramos_por_linea, capacidad_sentido_por_linea,
                            CAPACIDAD_TRANSBORDO_HORA)

parser = argparse.ArgumentParser(description="Simula la congestión de la red en bloques de 15 min para los días del manifiesto.")
parser.add_argument("--semilla", type=int, default=42, help="Semilla de los eventos estocásticos")
parser.add_argument("--salida", default="datos_procesados/dataset_features_entrenamiento.csv")
parser.add_argument("--ruido-aviso", type=float, default=None,
                    help="σ del ruido log-normal del aviso de restablecimiento (0 = aviso perfecto). "
                         "Sin este argumento no se genera la columna bloques_restantes_anunciados.")
parser.add_argument("--error-aviso-aditivo", type=int, default=None,
                    help="K: suma al aviso un error entero δ uniforme en {-K, ..., K} bloques de 15 min "
                         "(ver README.md, Sección 9). Puede anunciar 0 cuando el evento sigue. Se combina "
                         "con --ruido-aviso (σ = 0 si no se pasa).")
parser.add_argument("--prob-error-aviso", type=float, default=None,
                    help="p: con probabilidad p el aviso se equivoca en ±1 bloque de 15 min (δ = −1 o +1 con igual "
                         "probabilidad); si no, es exacto (ver README.md, Sección 11). No se combina con "
                         "--error-aviso-aditivo.")
parser.add_argument("--evento-fijo", action="append", default=[], metavar="FECHA;LINEA;ESTACION_A;ESTACION_B;HH:MM;BLOQUES;SEVERIDAD",
                    help="Agrega un incidente de plataforma determinista además de los aleatorios, p. ej. "
                         "'2026-01-13;9;Mixiuhca;Jamaica;07:30;8;1.0' (ejemplo de la Línea 9, README.md, Sección 17.4). "
                         "Se puede repetir.")
parser.add_argument("--sin-choques", action="store_true",
                    help="Desactiva los choques persistentes del Punto B (factores de demanda AR(1), eventos "
                         "masivos y recuperación gradual del servicio) para comparar contra el generador anterior "
                         "(README.md, Sección 18).")
args = parser.parse_args()
if args.prob_error_aviso is not None and args.error_aviso_aditivo is not None:
    parser.error("--prob-error-aviso y --error-aviso-aditivo son excluyentes")
# El aviso se genera si se pidió cualquiera de sus errores.
GENERAR_AVISO = any(a is not None for a in (args.ruido_aviso, args.error_aviso_aditivo, args.prob_error_aviso))
SIGMA_AVISO = args.ruido_aviso or 0.0
ERROR_ADITIVO_AVISO = args.error_aviso_aditivo or 0
PROB_ERROR_AVISO = args.prob_error_aviso or 0.0

print("Cargando infraestructura (gráfica base dirigida)...")
G_base = nx.read_gexf("grafo_base_metro.gexf")
if not G_base.is_directed():
    raise SystemExit("grafo_base_metro.gexf no es dirigido: vuelva a correr grafo_metro.py (README.md, Sección 17).")

print("Cargando manifiesto de días de simulación (generado por generador_sintetico_horario.py)...")
df_manifiesto = pd.read_csv("datos_procesados/manifiesto_dias_simulados.csv")

def funcion_penalizacion_bpr(tiempo_base_min, afluencia_tramo, capacidad_tramo, alpha=0.15, beta=4):
    """
    Calcula el nuevo tiempo de viaje usando la función BPR adaptada para transporte público.
    """
    if pd.isna(afluencia_tramo) or afluencia_tramo == 0:
        return tiempo_base_min

    # Relación Volumen/Capacidad (V/C) en EL TRAMO ESPECÍFICO
    saturacion = afluencia_tramo / capacidad_tramo
    tiempo_congestivo = tiempo_base_min * (1 + alpha * (saturacion ** beta))
    tiempo_maximo = tiempo_base_min * 4

    return min(tiempo_congestivo, tiempo_maximo)

# ====================================================================================
# RESOLUCIÓN TEMPORAL: BLOQUES DE 15 MINUTOS (limitación #4, ver README.md)
# ====================================================================================
# El snapshot se toma cada bloque de 15 min. La demanda O-D sigue siendo horaria; se
# reparte en bloques con interpolar_demanda_bloques(). Los bloques se numeran desde 0
# (05:00) hasta BLOQUES_POR_DIA - 1 (23:45).
MINUTOS_BLOQUE = 15
BLOQUES_POR_HORA = 60 // MINUTOS_BLOQUE
horas_operacion = range(5, 24)
BLOQUES_POR_DIA = len(horas_operacion) * BLOQUES_POR_HORA
bloques_operacion = range(BLOQUES_POR_DIA)

def hora_de_bloque(bloque):
    return horas_operacion[0] + bloque // BLOQUES_POR_HORA

def minuto_de_bloque(bloque):
    return (bloque % BLOQUES_POR_HORA) * MINUTOS_BLOQUE

# Tramos físicos de cada línea, como pares (u, v) con u < v (un par por tramo, no por
# sentido). Los eventos ocurren en un tramo físico y afectan a sus dos arcos.
edges_por_linea = tramos_por_linea(G_base)

# ====================================================================================
# CAPACIDAD POR LÍNEA Y POR SENTIDO (datos y supuestos en parametros_red.py)
# ====================================================================================
CAPACIDAD_SENTIDO_POR_LINEA = capacidad_sentido_por_linea(G_base)
print("Capacidad por sentido (pasajeros/hora):")
for _linea, _cap in sorted(CAPACIDAD_SENTIDO_POR_LINEA.items(), key=lambda x: x[1]):
    print(f"   Línea {_linea}: {_cap:,.0f}")

def capacidad_tramo(u, v):
    """Capacidad del arco u -> v (un sentido) en UN BLOQUE: la horaria repartida
    proporcionalmente (los trenes de un bloque de 15 min son 1/4 de los de la hora)."""
    if misma_linea(u, v):
        capacidad_hora = CAPACIDAD_SENTIDO_POR_LINEA[linea_de_nodo(u)]
    else:
        capacidad_hora = CAPACIDAD_TRANSBORDO_HORA
    return capacidad_hora / BLOQUES_POR_HORA

# ====================================================================================
# GENERADOR DE EVENTOS ESTOCÁSTICOS
# ====================================================================================
# Tasas calibradas con fuentes públicas (ver README.md, Sección 6.3). Siguen siendo una
# aproximación documentada, no una calibración estadística rigurosa.
TIPOS_EVENTO = ["lluvia", "falla_mecanica", "incidente_plataforma"]

# Líneas con tramos elevados/de superficie, más expuestas a lluvia.
LINEAS_SUPERFICIE = ["A", "B", "12"]

# Lluvia: número medio de días con lluvia por mes, Normal Climatológica 1981-2010 del SMN,
# estación 9048 Tacubaya Central (Obs). La probabilidad de que llueva en un día es
# días_con_lluvia / días_del_mes; un día lluvioso tiene un solo episodio que afecta a la
# ciudad (no un sorteo independiente por línea).
DIAS_CON_LLUVIA_POR_MES = {1: 2.8, 2: 2.2, 3: 3.6, 4: 7.2, 5: 11.5, 6: 17.6,
                           7: 22.0, 8: 21.0, 9: 17.9, 10: 9.9, 11: 3.0, 12: 1.5}
# Probabilidad de que un episodio de lluvia alcance a cada línea de superficie. Ilustrativa
# hasta contar con datos de la red pluviométrica del OH-IIUNAM (correlación espacial).
PROB_LLUVIA_ALCANZA_LINEA = 0.75

# Falla mecánica + incidente de plataforma: 3,708 incidentes con desalojo entre enero de
# 2018 y agosto de 2022 (STC vía Plataforma Nacional de Transparencia) ≈ 2.2 por día en
# 12 líneas -> λ ≈ 2.2 / (12 × (13 + 2.5 × 6)) ≈ 0.0065 por línea-hora valle. No hay
# desglose por causa: se reparte en la misma proporción que las tasas anteriores (5:3).
TASA_BASE_FALLA_MECANICA = 0.0041        # por línea
TASA_BASE_INCIDENTE_PLATAFORMA = 0.0024  # por línea

HORAS_PICO = {7, 8, 9, 18, 19, 20}
FACTOR_HORA_PICO = 2.5  # más carga -> más desgaste/afluencia -> más probabilidad de incidente

# Impacto de lluvia y falla mecánica: carga fantasma relativa a la capacidad del tramo
# (marcha lenta / menos trenes). El incidente de plataforma, en cambio, SUSPENDE el tramo.
FACTOR_IMPACTO_EVENTO = {
    "lluvia": 0.6,
    "falla_mecanica": 1.4,
}
# Suspensión: mientras dura el incidente, el servicio del tramo se interrumpe en cierres
# de MINUTOS_CICLO_CIERRE·s minutos por cada ciclo de MINUTOS_CICLO_CIERRE (la severidad s
# es la fracción del tiempo cerrado). Una fracción s de los pasajeros llega durante un
# cierre y espera en promedio la mitad -> retraso medio = s × MINUTOS_CICLO_CIERRE·s/2 =
# 30·s² minutos, constante mientras el evento está activo y 0 al terminar. Es la misma
# magnitud que el modelo horario de las Secciones 7-12.
# El retraso NO depende de cuánto falta para que termine el evento (ver README.md,
# Sección 14): con s²·R/2 (Sección 13) el modelo podía despejar R del retraso observado,
# porque s es una feature, y el aviso de restablecimiento quedaba redundante.
MINUTOS_CICLO_CIERRE = 60

def retraso_por_suspension(severidad):
    return severidad * (MINUTOS_CICLO_CIERRE * severidad / 2)

def tasa_evento(tipo_evento, hora):
    """Tasa por línea y BLOQUE: la horaria calibrada repartida entre los bloques de la
    hora, para conservar el número esperado de eventos por hora."""
    factor_hora = FACTOR_HORA_PICO if hora in HORAS_PICO else 1.0
    if tipo_evento == "falla_mecanica":
        return TASA_BASE_FALLA_MECANICA * factor_hora / BLOQUES_POR_HORA
    return TASA_BASE_INCIDENTE_PLATAFORMA * factor_hora / BLOQUES_POR_HORA

# Duración en bloques: 1 + Poisson(7), con tope de 4 horas. La media (~8 bloques = 2 h)
# coincide con la del sorteo horario anterior (1 + Poisson(1) horas, tope 4).
LAMBDA_DURACION_BLOQUES = 7
DURACION_MAXIMA_BLOQUES = 4 * BLOQUES_POR_HORA

def sortear_severidad_duracion(rng, n_ocurrencias=1):
    severidad = float(np.clip(rng.beta(2, 5) * min(n_ocurrencias, 3), 0.0, 1.0))
    duracion = int(np.clip(rng.poisson(LAMBDA_DURACION_BLOQUES) + 1, 1, DURACION_MAXIMA_BLOQUES))
    return severidad, duracion

def generar_eventos_del_dia(rng, fecha, bloques_operacion):
    """
    Lluvia: se sortea si el día es lluvioso (probabilidad mensual SMN) y, si lo es, un
    episodio con bloque de inicio uniforme (sin factor de hora pico: la lluvia no depende
    de la afluencia), severidad y duración, que alcanza a cada línea de superficie con
    PROB_LLUVIA_ALCANZA_LINEA (al menos a una).
    Falla mecánica / incidente de plataforma: para cada (bloque, línea) se sortea un proceso
    de Poisson y, si ocurre, severidad (Beta, sesgada a eventos leves), duración y tramo.
    Las duraciones se miden en bloques.
    """
    fecha_ts = pd.Timestamp(fecha)
    eventos = []

    prob_lluvia_dia = DIAS_CON_LLUVIA_POR_MES[fecha_ts.month] / fecha_ts.days_in_month
    if rng.random() < prob_lluvia_dia:
        bloque_inicio = int(rng.choice(list(bloques_operacion)))
        severidad, duracion = sortear_severidad_duracion(rng)
        alcanzadas = [l for l in LINEAS_SUPERFICIE if rng.random() < PROB_LLUVIA_ALCANZA_LINEA]
        if not alcanzadas:
            alcanzadas = [LINEAS_SUPERFICIE[rng.integers(len(LINEAS_SUPERFICIE))]]
        for linea in alcanzadas:
            eventos.append({
                "fecha": fecha,
                "tipo_evento": "lluvia",
                "linea": linea,
                "bloque_inicio": bloque_inicio,
                "duracion": duracion,
                "severidad": severidad,
                # La lluvia afecta a toda la línea de superficie, no un solo tramo.
                "tramos": list(edges_por_linea[linea]),
            })

    for bloque in bloques_operacion:
        for tipo_evento in ["falla_mecanica", "incidente_plataforma"]:
            for linea, tramos_linea in edges_por_linea.items():
                n_ocurrencias = rng.poisson(tasa_evento(tipo_evento, hora_de_bloque(bloque)))
                if n_ocurrencias <= 0:
                    continue
                severidad, duracion = sortear_severidad_duracion(rng, n_ocurrencias)
                # Localizado en un tramo.
                idx = rng.integers(len(tramos_linea))
                eventos.append({
                    "fecha": fecha,
                    "tipo_evento": tipo_evento,
                    "linea": linea,
                    "bloque_inicio": bloque,
                    "duracion": duracion,
                    "severidad": severidad,
                    "tramos": [tramos_linea[idx]],
                })
    eventos.extend(eventos_fijos_de(fecha))
    for i, evento in enumerate(eventos):
        evento["id"] = i  # identifica el evento dentro del día (caché de rutas desviadas)
    return eventos

def clave_arista(u, v):
    return (u, v) if u <= v else (v, u)

def eventos_fijos_de(fecha):
    """Incidentes deterministas pedidos con --evento-fijo para esta fecha. No consumen
    números aleatorios: los eventos aleatorios de la semilla no cambian."""
    eventos = []
    for texto in args.evento_fijo:
        f, linea, est_a, est_b, hhmm, bloques, severidad = [x.strip() for x in texto.split(";")]
        if f != str(fecha):
            continue
        andenes = {n: d.get('nombre') for n, d in G_base.nodes(data=True) if linea_de_nodo(n) == linea}
        tramo = [(u, v) for u, v in edges_por_linea[linea] if {andenes.get(u), andenes.get(v)} == {est_a, est_b}]
        if not tramo:
            raise SystemExit(f"--evento-fijo: no hay tramo {est_a}-{est_b} en la Línea {linea}")
        hora, minuto = map(int, hhmm.split(":"))
        eventos.append({
            "fecha": fecha, "tipo_evento": "incidente_plataforma", "linea": linea,
            "bloque_inicio": (hora - horas_operacion[0]) * BLOQUES_POR_HORA + minuto // MINUTOS_BLOQUE,
            "duracion": int(bloques), "severidad": float(severidad), "tramos": tramo,
        })
        print(f"   Evento fijo: incidente en L{linea} {est_a}-{est_b} desde {hhmm}, {bloques} bloques, severidad {severidad}")
    return eventos


def arcos_de_tramo(u, v):
    """Los dos arcos dirigidos de un tramo físico (solo los que existen en la gráfica)."""
    return [a for a in ((u, v), (v, u)) if G_base.has_edge(*a)]

# ====================================================================================
# MOTOR DE SIMULACIÓN (multi-día)
# ====================================================================================
print("Iniciando motor de simulación y captura de snapshots (multi-día)...")

# Diccionario para mapear nombres de estaciones a sus IDs en la gráfica para el ruteo
nombre_a_nodos = {}
for n, data in G_base.nodes(data=True):
    nombre = data.get('nombre')
    if nombre:
        nombre_a_nodos.setdefault(nombre, []).append(n)

# Índice de arcos dirigidos: la carga de cada día se guarda como matriz (arco, bloque).
arcos = list(G_base.edges())
indice_arco = {a: i for i, a in enumerate(arcos)}
CAPACIDAD_ARCO = np.array([capacidad_tramo(u, v) for u, v in arcos])

# --- Caché de rutas estáticas ---
# La ruta "habitual" de cada par origen-destino es la más corta con el peso ESTÁTICO
# 'tiempo_minutos', que no cambia entre bloques ni entre días: se calcula una vez por par
# y se reutiliza. Cuando hay un evento, parte de la demanda abandona esta ruta (ver
# REDISTRIBUCIÓN DE LA DEMANDA, más abajo).
cache_rutas = {}

def obtener_tramos_ruta(origen_nombre, destino_nombre):
    clave = (origen_nombre, destino_nombre)
    if clave in cache_rutas:
        return cache_rutas[clave]
    if origen_nombre not in nombre_a_nodos or destino_nombre not in nombre_a_nodos:
        cache_rutas[clave] = None
        return None
    nodo_origen = nombre_a_nodos[origen_nombre][0]
    nodo_destino = nombre_a_nodos[destino_nombre][0]
    try:
        ruta = nx.shortest_path(G_base, source=nodo_origen, target=nodo_destino, weight='tiempo_minutos')
        tramos = list(zip(ruta[:-1], ruta[1:]))
    except nx.NetworkXNoPath:
        tramos = None
    cache_rutas[clave] = tramos
    return tramos

rng = np.random.default_rng(args.semilla)
print(f"Semilla de eventos estocásticos: {args.semilla}")
# Generador aparte para el ruido del aviso: sortear de `rng` desplazaría la secuencia de
# eventos y el dataset dejaría de ser comparable con el de la misma semilla sin aviso.
rng_aviso = np.random.default_rng(args.semilla + 1_000_000)
if GENERAR_AVISO:
    print(f"Aviso de restablecimiento con ruido σ = {SIGMA_AVISO}, error aditivo ±{ERROR_ADITIVO_AVISO} "
          f"y probabilidad de error ±1 = {PROB_ERROR_AVISO}")

def bloques_restantes_de(evento, bloque):
    """Bloques en que el evento sigue activo, contando el actual (>= 1 si está activo)."""
    return evento['bloque_inicio'] + evento['duracion'] - bloque

def bloques_restantes_anunciados(evento, bloque):
    """
    Aviso de tiempo estimado de restablecimiento (ver README.md, Sección 7.5). El STC lo
    publica para incidentes y fallas; la lluvia no lo trae (-1). Restante real = bloques
    completos que el evento seguirá activo después de este (0 = termina al cerrar el bloque).
    El ruido multiplicativo (log-normal) nunca se equivoca con un evento que termina en este
    bloque; el error aditivo δ sí (anuncia 0 cuando sigue, o 1 cuando termina). Los errores
    se miden en bloques: δ = ±1 equivale a ±15 min. Con --prob-error-aviso, δ = ±1 solo en
    una fracción p de los avisos.
    """
    if evento['tipo_evento'] == 'lluvia':
        return -1
    restante_real = max(bloques_restantes_de(evento, bloque) - 1, 0)
    epsilon = rng_aviso.normal(0, SIGMA_AVISO) if SIGMA_AVISO > 0 else 0.0
    delta = int(rng_aviso.integers(-ERROR_ADITIVO_AVISO, ERROR_ADITIVO_AVISO + 1)) if ERROR_ADITIVO_AVISO > 0 else 0
    if PROB_ERROR_AVISO > 0 and rng_aviso.random() < PROB_ERROR_AVISO:
        delta = int(rng_aviso.choice([-1, 1]))
    return max(int(round(restante_real * np.exp(epsilon))) + delta, 0)

def interpolar_demanda_bloques(demanda_por_hora):
    """
    Reparte en bloques de 15 min una demanda horaria (arreglo de forma (n_filas, n_horas);
    desde la Sección 17 cada fila es un par origen-destino). La demanda O-D solo existe por
    hora, así que se interpola linealmente entre los centros de horas vecinas (la primera y
    la última hora no tienen vecina hacia fuera: ahí el perfil es plano) y se reescala para
    que los bloques de cada hora sumen exactamente la demanda de esa hora.
    Devuelve un arreglo de forma (n_filas, BLOQUES_POR_DIA).
    """
    carga = np.asarray(demanda_por_hora, dtype=float)
    anterior = np.concatenate([carga[:, :1], carga[:, :-1]], axis=1)
    siguiente = np.concatenate([carga[:, 1:], carga[:, -1:]], axis=1)
    # Posición del centro de cada bloque respecto al centro de su hora, en horas:
    # -0.375, -0.125, +0.125, +0.375 con bloques de 15 min.
    desfase = (np.arange(BLOQUES_POR_HORA) + 0.5) / BLOQUES_POR_HORA - 0.5
    vecina = np.where(desfase < 0, anterior[..., None], siguiente[..., None])
    perfil = carga[..., None] + np.abs(desfase) * (vecina - carga[..., None])
    suma = perfil.sum(axis=-1, keepdims=True)
    bloques = np.divide(carga[..., None] * perfil, suma, out=np.zeros_like(perfil), where=suma > 0)
    return bloques.reshape(len(carga), -1)

# ====================================================================================
# REDISTRIBUCIÓN DE LA DEMANDA ANTE UN EVENTO (comentario A del asesor; README.md, 17.4)
# ====================================================================================
# Antes la demanda seguía su ruta habitual aunque un tramo estuviera suspendido, así que
# el ejemplo de la Línea 9 no podía ocurrir: nadie se desviaba y la línea alterna nunca se
# saturaba. Ahora, mientras un incidente o una falla está activo, una fracción de los
# usuarios cuya ruta habitual cruza el tramo afectado se desvía por la ruta que un usuario
# informado del evento percibe como más rápida (tiempo ideal + penalización del evento, sin
# conocer la congestión que el propio desvío va a causar). Esa carga desviada se suma a
# los arcos de la ruta alterna y entra al BPR: es el "contagio" de la demanda desviada.
# SUPUESTOS (ilustrativos, por calibrar; ver README.md, Sección 17.4):
# - Solo incidentes y fallas provocan desvío; la lluvia es una marcha lenta generalizada sin
#   aviso de cierre de un tramo.
# - La fracción que se desvía crece con la severidad: FRACCION_DESVIO_MAX × s.
# - La información se difunde en BLOQUES_RAMPA_DESVIO bloques: en el primer bloque del
#   evento solo se desvía una parte de esa fracción (los usuarios que ya iban en camino o
#   que no han visto el aviso siguen en su ruta).
# - Recuperación gradual: al terminar el evento la demanda desviada vuelve a su ruta en
#   BLOQUES_RECUPERACION bloques, no de golpe.
TIPOS_CON_DESVIO = ("incidente_plataforma", "falla_mecanica")
FRACCION_DESVIO_MAX = 0.8
BLOQUES_RAMPA_DESVIO = 2
BLOQUES_RECUPERACION = 2

def penalizacion_percibida(evento, u, v):
    """Minutos extra que un usuario informado del evento espera en el arco u -> v. Solo usa
    el evento, no la demanda: el usuario no conoce la congestión que el desvío va a causar."""
    if evento['tipo_evento'] == 'incidente_plataforma':
        return retraso_por_suspension(evento['severidad'])
    tiempo_ideal = G_base[u][v]['tiempo_minutos']
    capacidad = capacidad_tramo(u, v)
    carga_fantasma = evento['severidad'] * FACTOR_IMPACTO_EVENTO[evento['tipo_evento']] * capacidad
    return funcion_penalizacion_bpr(tiempo_ideal, carga_fantasma, capacidad) - tiempo_ideal

def tope_desvio(evento, edad):
    return FRACCION_DESVIO_MAX * evento['severidad'] * min(1.0, (edad + 1) / BLOQUES_RAMPA_DESVIO)

def fraccion_desvio(evento, bloque):
    """Fracción de la demanda expuesta al evento que va desviada en este bloque."""
    if evento['tipo_evento'] not in TIPOS_CON_DESVIO:
        return 0.0
    edad = bloque - evento['bloque_inicio']
    if edad < 0:
        return 0.0
    if edad < evento['duracion']:
        return tope_desvio(evento, edad)
    bloques_desde_fin = edad - evento['duracion'] + 1
    if bloques_desde_fin > BLOQUES_RECUPERACION:
        return 0.0
    return tope_desvio(evento, evento['duracion'] - 1) * (1 - bloques_desde_fin / (BLOQUES_RECUPERACION + 1))

def evento_activo(evento, bloque):
    return evento['bloque_inicio'] <= bloque < evento['bloque_inicio'] + evento['duracion']

# ====================================================================================
# CHOQUES PERSISTENTES (comentario B del asesor; README.md, Sección 18)
# ====================================================================================
# Si la congestión recurrente fuera "perfil horario + ruido independiente", el promedio
# histórico por franja sería el mejor predictor posible por construcción y la segunda
# condición de refutación caería por cómo está escrito el generador. Se agregan tres
# desviaciones PERSISTENTES respecto del perfil, que un modelo puede detectar en los
# últimos bloques observados y el promedio histórico no:
#   1. Factores de demanda AR(1): un día (o un corredor) con demanda alta sigue alto
#      varias horas.
#   2. Eventos masivos (conciertos, partidos): pulsos de demanda hacia una sede que crecen
#      durante dos horas antes del evento y se vacían al terminar.
#   3. Recuperación gradual del servicio: al terminar una falla o un incidente, el retraso
#      no desaparece de golpe; decae en BLOQUES_RECUPERACION_SERVICIO bloques (pasajeros
#      acumulados en andenes y trenes fuera de intervalo).
# Las tres condiciones del esqueleto:
#   - Familia paramétrica distinta a la del modelo: procesos log-normales AR(1), pulsos
#     deterministas y decaimientos lineales, frente a un bosque aleatorio sobre rezagos.
#   - Parámetros CONGELADOS antes de entrenar: los valores de abajo se fijaron el
#     2026-12-12, antes de generar cualquier dataset con ellos, y no se ajustan después de
#     ver resultados.
#   - Clase de escenarios impredecibles: el modelo no recibe los factores AR(1) ni el
#     calendario de eventos masivos; solo ve sus efectos en la congestión observada.
# Todos los valores son SUPUESTOS ILUSTRATIVOS por calibrar (comentario C).
CHOQUES_ACTIVOS = not args.sin_choques

# 1. Factores AR(1) multiplicativos sobre la demanda O-D, en escala logarítmica:
#    log f(b) = g(b) + l_linea(b), con g común a toda la red y l_linea propio de la línea
#    del origen del viaje. Cada proceso es estacionario con desviación estándar SD y
#    autocorrelación PHI por bloque (vida media = ln 0.5 / ln PHI bloques). Se corrige la
#    media para que E[f] = 1: los choques no cambian la demanda esperada, solo la desvían.
PHI_CHOQUE_RED = 0.95        # vida media ~13.5 bloques (~3.4 h)
SD_CHOQUE_RED = 0.10         # ±10% de la demanda de toda la red (1 desviación estándar)
PHI_CHOQUE_LINEA = 0.90      # vida media ~6.6 bloques (~1.6 h)
SD_CHOQUE_LINEA = 0.08       # ±8% adicional por corredor

# 2. Eventos masivos: sedes junto a una estación del Metro y aforo aproximado.
SEDES_EVENTOS_MASIVOS = [
    ("Ciudad Deportiva", "Estadio GNP Seguros", 65000),
    ("Velódromo", "Palacio de los Deportes", 20000),
    ("Ferrería y Arena Ciudad de México", "Arena Ciudad de México", 22000),
    ("Auditorio", "Auditorio Nacional", 10000),
    ("Universidad", "Estadio Olímpico Universitario", 48000),
    ("San Antonio", "Estadio Ciudad de los Deportes", 33000),
]
TASA_EVENTOS_MASIVOS = {"laboral": 0.25, "fin_de_semana": 0.70}   # eventos por día (Poisson)
OCUPACION_EVENTO = (0.7, 1.0)          # fracción del aforo, uniforme
PARTICIPACION_METRO_EVENTO = 0.35      # asistentes que llegan y se van en Metro
HORA_INICIO_EVENTO = {"laboral": (19, 21), "fin_de_semana": (16, 20)}  # rango de inicio
DURACION_EVENTO_BLOQUES = 12           # 3 h
# Reparto de las llegadas en los 8 bloques (2 h) previos al inicio, creciente, y de las
# salidas en los 4 bloques (1 h) posteriores al fin, decreciente.
PERFIL_LLEGADA_EVENTO = np.arange(1, 9, dtype=float)
PERFIL_SALIDA_EVENTO = np.array([4, 3, 2, 1], dtype=float)

# 3. Recuperación gradual del servicio tras una falla o un incidente.
BLOQUES_RECUPERACION_SERVICIO = 3

rng_choques = np.random.default_rng(args.semilla + 2_000_000)
if CHOQUES_ACTIVOS:
    print("Choques persistentes (Punto B) activos: factores AR(1), eventos masivos y recuperación gradual.")
else:
    print("Choques persistentes (Punto B) DESACTIVADOS (--sin-choques).")

def linea_de_estacion(nombre):
    """Línea del primer andén de la estación (el mismo que usa el ruteo)."""
    return linea_de_nodo(nombre_a_nodos[nombre][0]) if nombre in nombre_a_nodos else None

LINEAS_RED = sorted(edges_por_linea)

def proceso_ar1(rng_local, phi, sd, n):
    x = np.empty(n)
    x[0] = rng_local.normal(0, sd)
    innovacion = sd * np.sqrt(1 - phi ** 2)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng_local.normal(0, innovacion)
    return x

def factores_demanda_del_dia(rng_local):
    """Factor multiplicativo por línea de origen y bloque: {linea: arreglo(BLOQUES_POR_DIA)}."""
    red = proceso_ar1(rng_local, PHI_CHOQUE_RED, SD_CHOQUE_RED, BLOQUES_POR_DIA)
    correccion = 0.5 * (SD_CHOQUE_RED ** 2 + SD_CHOQUE_LINEA ** 2)
    return {linea: np.exp(red + proceso_ar1(rng_local, PHI_CHOQUE_LINEA, SD_CHOQUE_LINEA, BLOQUES_POR_DIA) - correccion)
            for linea in LINEAS_RED}

def generar_eventos_masivos(rng_local, fecha, tipo_dia):
    """Eventos masivos del día: a lo más uno por sede, sedes sin repetir."""
    n = min(rng_local.poisson(TASA_EVENTOS_MASIVOS[tipo_dia]), len(SEDES_EVENTOS_MASIVOS))
    indices = rng_local.choice(len(SEDES_EVENTOS_MASIVOS), size=n, replace=False) if n else []
    eventos = []
    for i in indices:
        estacion, sede, aforo = SEDES_EVENTOS_MASIVOS[i]
        h0, h1 = HORA_INICIO_EVENTO[tipo_dia]
        bloque_inicio = int(rng_local.integers((h0 - horas_operacion[0]) * BLOQUES_POR_HORA,
                                               (h1 - horas_operacion[0]) * BLOQUES_POR_HORA + 1))
        asistentes_metro = aforo * rng_local.uniform(*OCUPACION_EVENTO) * PARTICIPACION_METRO_EVENTO
        eventos.append({"fecha": fecha, "estacion": estacion, "sede": sede, "bloque_inicio": bloque_inicio,
                        "hora_inicio": f"{hora_de_bloque(bloque_inicio)}:{minuto_de_bloque(bloque_inicio):02d}",
                        "asistentes_metro": round(asistentes_metro)})
    return eventos

def demanda_eventos_masivos(eventos, od_bloque_df):
    """
    Viajes adicionales de los eventos masivos, como DataFrame (origen, destino) x bloque.
    Los asistentes llegan desde las estaciones en proporción a su demanda del día y
    regresan a la misma estación. Las salidas posteriores al cierre del servicio se pierden
    (el Metro cierra a las 24:00).
    """
    origenes = od_bloque_df.sum(axis=1).groupby(level='origen').sum()
    filas = []
    for ev in eventos:
        if ev['estacion'] not in nombre_a_nodos:
            continue
        pesos = origenes.drop(ev['estacion'], errors='ignore')
        pesos = pesos / pesos.sum()
        llegada = np.zeros(BLOQUES_POR_DIA)
        salida = np.zeros(BLOQUES_POR_DIA)
        for perfil, inicio, destino_arr in ((PERFIL_LLEGADA_EVENTO, ev['bloque_inicio'] - len(PERFIL_LLEGADA_EVENTO), llegada),
                                            (PERFIL_SALIDA_EVENTO, ev['bloque_inicio'] + DURACION_EVENTO_BLOQUES, salida)):
            for k, w in enumerate(perfil / perfil.sum()):
                if 0 <= inicio + k < BLOQUES_POR_DIA:
                    destino_arr[inicio + k] += w * ev['asistentes_metro']
        for estacion, w in pesos.items():
            filas.append(((estacion, ev['estacion']), w * llegada))
            filas.append(((ev['estacion'], estacion), w * salida))
    if not filas:
        return od_bloque_df.iloc[:0]
    indice = pd.MultiIndex.from_tuples([f[0] for f in filas], names=od_bloque_df.index.names)
    return pd.DataFrame(np.vstack([f[1] for f in filas]), index=indice, columns=od_bloque_df.columns)

def recuperacion_servicio(evento, bloque):
    """Fracción del impacto de una falla/incidente que persiste después de que termina:
    decae linealmente en BLOQUES_RECUPERACION_SERVICIO bloques (0 si no aplica)."""
    if not CHOQUES_ACTIVOS or evento['tipo_evento'] not in TIPOS_CON_DESVIO:
        return 0.0
    bloques_desde_fin = bloque - (evento['bloque_inicio'] + evento['duracion']) + 1
    if not 1 <= bloques_desde_fin <= BLOQUES_RECUPERACION_SERVICIO:
        return 0.0
    return 1 - bloques_desde_fin / (BLOQUES_RECUPERACION_SERVICIO + 1)

registro_factores = []
registro_masivos = []

datos_ml = []
verificacion_fifo = []
total_eventos_generados = 0
# Ventanas del snapshot: 4 rezagos (hasta 60 min atrás) y 4 horizontes de predicción
# (15, 30, 45 y 60 min), el rango de 10-60 min que pide el objetivo de la tesis.
N_REZAGOS = BLOQUES_POR_HORA
N_HORIZONTES = BLOQUES_POR_HORA
indice_hora = {h: i for i, h in enumerate(horas_operacion)}

for _, fila_manifiesto in df_manifiesto.iterrows():
    dia_simulacion = fila_manifiesto['fecha']
    tipo_dia = fila_manifiesto['tipo_dia']
    print(f"\n=== Simulando {dia_simulacion} ({tipo_dia}) ===")

    df_od = pd.read_csv(fila_manifiesto['archivo_od'])
    eventos_dia = generar_eventos_del_dia(rng, dia_simulacion, bloques_operacion)
    total_eventos_generados += len(eventos_dia)
    print(f"   Eventos estocásticos generados: {len(eventos_dia)}")

    # 1. DEMANDA POR PAR ORIGEN-DESTINO, REPARTIDA EN BLOQUES DE 15 MIN
    df_od = df_od[df_od['hora'].isin(indice_hora)]
    od_hora = (df_od.groupby(['origen', 'destino', 'hora'])['pasajeros_viaje'].sum()
               .unstack('hora', fill_value=0).reindex(columns=list(horas_operacion), fill_value=0))
    od_bloque_df = pd.DataFrame(interpolar_demanda_bloques(od_hora.to_numpy()), index=od_hora.index)

    # 1b. CHOQUES PERSISTENTES (Punto B): factores AR(1) por línea de origen y eventos masivos.
    if CHOQUES_ACTIVOS:
        factores = factores_demanda_del_dia(rng_choques)
        linea_origen = od_bloque_df.index.get_level_values('origen').map(linea_de_estacion)
        matriz_factores = np.vstack([factores.get(l, np.ones(BLOQUES_POR_DIA)) for l in linea_origen])
        od_bloque_df = od_bloque_df * matriz_factores
        masivos = generar_eventos_masivos(rng_choques, dia_simulacion, tipo_dia)
        if masivos:
            od_bloque_df = (pd.concat([od_bloque_df, demanda_eventos_masivos(masivos, od_bloque_df)])
                            .groupby(level=['origen', 'destino']).sum())
        for linea, f in factores.items():
            registro_factores.extend({'fecha': dia_simulacion, 'linea': linea, 'bloque': b, 'factor': round(x, 4)}
                                     for b, x in enumerate(f))
        registro_masivos.extend(masivos)
        print(f"   Factor de demanda de la red: {min(f.min() for f in factores.values()):.2f}"
              f"-{max(f.max() for f in factores.values()):.2f}; eventos masivos: "
              + (", ".join(f"{m['sede']} {m['hora_inicio']} ({m['asistentes_metro']:,} en Metro)" for m in masivos) or "ninguno"))

    # 2. RUTA HABITUAL Y CARGA POR ARCO DIRIGIDO
    # carga[arco, bloque] = pasajeros que recorren ese arco en ese sentido en el bloque.
    rutas_pares = [obtener_tramos_ruta(o, d) for o, d in od_bloque_df.index]
    con_ruta = np.array([r is not None for r in rutas_pares])
    od_bloque = od_bloque_df.to_numpy()[con_ruta]
    rutas_pares = [r for r in rutas_pares if r is not None]
    nodos_pares = [(r[0][0], r[-1][1]) for r in rutas_pares]
    arcos_ruta = [np.array([indice_arco[a] for a in r]) for r in rutas_pares]
    filas = np.concatenate(arcos_ruta)
    columnas = np.repeat(np.arange(len(arcos_ruta)), [len(r) for r in arcos_ruta])
    incidencia = sparse.csr_matrix((np.ones(len(filas)), (filas, columnas)), shape=(len(arcos), len(arcos_ruta)))
    carga = np.asarray(incidencia @ od_bloque)
    # Demanda que un evento podría empujar a cada arco (feature del modelo, ver 17.5).
    desvio_potencial = np.zeros_like(carga)

    # Pares cuya ruta habitual cruza cada tramo físico (para saber a quién afecta un evento).
    pares_por_tramo = collections.defaultdict(list)
    for p, ruta in enumerate(rutas_pares):
        for u, v in ruta:
            if misma_linea(u, v):
                pares_por_tramo[clave_arista(u, v)].append(p)

    # 3. REDISTRIBUCIÓN DE LA DEMANDA ANTE EVENTOS
    # La gráfica "percibida" depende solo del conjunto de eventos en curso: se cachea, igual
    # que las rutas alternas de cada par bajo ese conjunto.
    cache_percibido = {}
    pasajeros_desviados_dia = 0.0
    for bloque in bloques_operacion:
        en_curso = [(e, fraccion_desvio(e, bloque)) for e in eventos_dia]
        en_curso = [(e, f) for e, f in en_curso if f > 0]
        if not en_curso:
            continue
        firma = frozenset(e['id'] for e, _ in en_curso)
        if firma not in cache_percibido:
            penalizacion = collections.defaultdict(float)
            for e, _ in en_curso:
                for u, v in e['tramos']:
                    for a, b in arcos_de_tramo(u, v):
                        penalizacion[(a, b)] = max(penalizacion[(a, b)], penalizacion_percibida(e, a, b))
            G_percibido = G_base.copy()
            for a, b, data in G_percibido.edges(data=True):
                data['peso_percibido'] = data['tiempo_minutos'] + penalizacion.get((a, b), 0.0)
            cache_percibido[firma] = {'G': G_percibido, 'caminos': {}, 'alternas': {}}
        percibido = cache_percibido[firma]

        # Fracción desviada de cada par afectado (el evento más fuerte de su ruta manda) y si
        # alguno de sus eventos sigue activo (para el desvío potencial).
        fraccion_par, par_con_evento_activo = {}, set()
        for e, f in en_curso:
            for u, v in e['tramos']:
                for p in pares_por_tramo.get(clave_arista(u, v), ()):
                    fraccion_par[p] = max(fraccion_par.get(p, 0.0), f)
                    if evento_activo(e, bloque):
                        par_con_evento_activo.add(p)

        for p, f in fraccion_par.items():
            if p not in percibido['alternas']:
                o, d = nodos_pares[p]
                if o not in percibido['caminos']:
                    percibido['caminos'][o] = nx.single_source_dijkstra_path(percibido['G'], o, weight='peso_percibido')
                camino = percibido['caminos'][o].get(d)
                alterna = None
                if camino is not None:
                    arcos_alterna = np.array([indice_arco[a] for a in zip(camino[:-1], camino[1:])])
                    if not np.array_equal(arcos_alterna, arcos_ruta[p]):
                        alterna = arcos_alterna
                percibido['alternas'][p] = alterna
            alterna = percibido['alternas'][p]
            if alterna is None:
                continue  # no hay una ruta percibida mejor: el usuario se queda en la suya
            demanda = od_bloque[p, bloque]
            desviados = f * demanda
            carga[arcos_ruta[p], bloque] -= desviados
            carga[alterna, bloque] += desviados
            pasajeros_desviados_dia += desviados
            if p in par_con_evento_activo:
                nuevos = np.setdiff1d(alterna, arcos_ruta[p])
                desvio_potencial[nuevos, bloque] += demanda
    print(f"   Pasajeros desviados por eventos (suma de bloques): {pasajeros_desviados_dia:,.0f}")

    grafos_temporales = {}
    info_eventos_por_bloque = {}
    pesos_dia = np.zeros((len(arcos), BLOQUES_POR_DIA))

    for bloque in bloques_operacion:
        G_bloque = G_base.copy()

        # 4. EVENTOS ESTOCÁSTICOS ACTIVOS ESTE BLOQUE
        eventos_activos = [e for e in eventos_dia if evento_activo(e, bloque)]
        info_tramos_bloque = {}
        carga_fantasma_por_tramo = collections.defaultdict(float)
        retraso_suspension_por_tramo = collections.defaultdict(float)
        for evento in eventos_activos:
            for u, v in evento['tramos']:
                k = clave_arista(u, v)
                if evento['tipo_evento'] == 'incidente_plataforma':
                    retraso_suspension_por_tramo[k] = max(
                        retraso_suspension_por_tramo[k],
                        retraso_por_suspension(evento['severidad']))
                else:
                    # Capacidad de un sentido: los dos arcos del tramo tienen la misma.
                    carga_fantasma_por_tramo[k] += evento['severidad'] * FACTOR_IMPACTO_EVENTO[evento['tipo_evento']] * capacidad_tramo(u, v)
                previo = info_tramos_bloque.get(k)
                if previo is None or evento['severidad'] > previo['severidad']:
                    info_tramos_bloque[k] = {
                        'tipo_evento': evento['tipo_evento'],
                        'severidad': evento['severidad'],
                        # Edad del evento: bloques desde que empezó (0 en su primer bloque).
                        # Solo usa bloque_inicio, que sería observable en tiempo real; la
                        # duración NO se expone al modelo (no se conoce hasta que termina).
                        'edad': bloque - evento['bloque_inicio'],
                    }
                    if GENERAR_AVISO:
                        info_tramos_bloque[k]['aviso'] = bloques_restantes_anunciados(evento, bloque)
        info_eventos_por_bloque[bloque] = info_tramos_bloque

        # 4b. RECUPERACIÓN GRADUAL (Punto B): el impacto de una falla o incidente que ya
        # terminó decae linealmente. El tramo ya no figura con evento (hay_evento = 0): el
        # modelo solo puede inferir la recuperación de la congestión reciente.
        for evento in eventos_dia:
            resto = recuperacion_servicio(evento, bloque)
            if resto <= 0:
                continue
            for u, v in evento['tramos']:
                k = clave_arista(u, v)
                if evento['tipo_evento'] == 'incidente_plataforma':
                    retraso_suspension_por_tramo[k] = max(retraso_suspension_por_tramo[k],
                                                          resto * retraso_por_suspension(evento['severidad']))
                else:
                    carga_fantasma_por_tramo[k] += resto * evento['severidad'] * FACTOR_IMPACTO_EVENTO[evento['tipo_evento']] * capacidad_tramo(u, v)

        # 5. CÁLCULO DE CONGESTIÓN (BPR) POR ARCO DIRIGIDO (Sección 17.2): V es la carga del
        # arco en SU sentido (ya con la demanda desviada) y C la capacidad de un sentido.
        # La carga fantasma de un evento se suma solo para calcular el tiempo congestionado,
        # NO se escribe en 'carga_pasajeros' (esa columna refleja únicamente el ridership
        # real del arco). La suspensión por incidente de plataforma se suma después del BPR.
        for u, v, data in G_bloque.edges(data=True):
            i = indice_arco[(u, v)]
            carga_arco = max(carga[i, bloque], 0.0)
            tiempo_ideal = data.get('tiempo_minutos', 2.0)
            k = clave_arista(u, v)
            carga_efectiva = carga_arco + carga_fantasma_por_tramo.get(k, 0.0)

            nuevo_tiempo = funcion_penalizacion_bpr(tiempo_ideal, carga_efectiva, CAPACIDAD_ARCO[i])
            nuevo_tiempo += retraso_suspension_por_tramo.get(k, 0.0)

            data['carga_pasajeros'] = round(carga_arco, 1)
            data['weight'] = round(nuevo_tiempo, 2)
            data['congestibilidad'] = round(nuevo_tiempo - tiempo_ideal, 2)
            data['desvio_potencial_vc'] = round(desvio_potencial[i, bloque] / CAPACIDAD_ARCO[i], 4)
            pesos_dia[i, bloque] = nuevo_tiempo

        grafos_temporales[bloque] = G_bloque

    # 6. VERIFICACIÓN DE LA PROPIEDAD FIFO (README.md, Sección 17.6). Con tiempos que
    # cambian por bloques, quien entra a un arco al inicio del bloque b+1 no debe salir antes
    # que quien entró al inicio del bloque b: τ(b+1) ≥ τ(b) − 15 min. Si el tiempo de un arco
    # cae más de un bloque entre bloques consecutivos, esperar en el andén permitiría llegar
    # antes y Dijkstra dependiente del tiempo dejaría de ser exacto.
    caida = pesos_dia[:, :-1] - pesos_dia[:, 1:]
    verificacion_fifo.append({
        'fecha': dia_simulacion,
        'transiciones': caida.size,
        'transiciones_con_caida': int((caida > 1e-9).sum()),
        'violaciones_fifo': int((caida > MINUTOS_BLOQUE).sum()),
        'caida_maxima_min': round(float(caida.max()), 3),
    })

    # --- DATA PIPELINE: Extracción de snapshots para Machine Learning ---
    # Solo bloques con N_REZAGOS bloques previos y N_HORIZONTES bloques posteriores el
    # mismo día (no se cruza la noche: el servicio se interrumpe). Una fila por arco
    # dirigido: cada sentido de un tramo tiene su propia congestión.
    for bloque in bloques_operacion[N_REZAGOS:BLOQUES_POR_DIA - N_HORIZONTES]:
        G_actual = grafos_temporales[bloque]
        info_tramos_actual = info_eventos_por_bloque[bloque]

        for u, v, data in G_actual.edges(data=True):
            nombre_origen = G_actual.nodes[u].get('nombre', str(u))
            nombre_destino = G_actual.nodes[v].get('nombre', str(v))
            tramo_id = f"{nombre_origen}-{nombre_destino}"

            # Un evento afecta a los dos sentidos de su tramo físico.
            info_evento = info_tramos_actual.get(clave_arista(u, v))
            hay_evento = int(info_evento is not None)
            tipo_evento = info_evento['tipo_evento'] if info_evento else 'ninguno'
            severidad_evento = round(info_evento['severidad'], 4) if info_evento else 0.0
            edad_evento = info_evento['edad'] if info_evento else -1  # -1 = sin evento

            def congestibilidad_en(desfase):
                return grafos_temporales[bloque + desfase][u][v].get('congestibilidad', 0)

            datos_ml.append({
                'fecha': dia_simulacion,
                'tipo_dia': tipo_dia,
                'hora': hora_de_bloque(bloque),
                'minuto': minuto_de_bloque(bloque),
                'bloque': bloque,
                'nodo_origen': u,
                'nodo_destino': v,
                'tramo': tramo_id,
                'origen': nombre_origen,
                'tiempo_ideal': data.get('tiempo_minutos', 0),
                'carga_pasajeros_red': data.get('carga_pasajeros', 0),
                **{f'congestibilidad_t_minus_{r}': congestibilidad_en(-r) for r in range(N_REZAGOS, 0, -1)},
                'congestibilidad_t': data.get('congestibilidad', 0),
                'hay_evento': hay_evento,
                'tipo_evento': tipo_evento,
                'severidad_evento': severidad_evento,
                'edad_evento': edad_evento,
                'desvio_potencial_vc': data.get('desvio_potencial_vc', 0.0),
                **({'bloques_restantes_anunciados': info_evento['aviso'] if info_evento else -1}
                   if GENERAR_AVISO else {}),
                **{f'target_congestibilidad_t_plus_{h}': congestibilidad_en(h) for h in range(1, N_HORIZONTES + 1)},
            })

print(f"\nTotal de eventos estocásticos generados en {len(df_manifiesto)} días: {total_eventos_generados}")

os.makedirs(os.path.dirname(args.salida) or ".", exist_ok=True)
df_fifo = pd.DataFrame(verificacion_fifo)
if CHOQUES_ACTIVOS:
    directorio = os.path.dirname(args.salida) or "."
    pd.DataFrame(registro_factores).to_csv(os.path.join(directorio, "factores_demanda.csv"), index=False)
    pd.DataFrame(registro_masivos, columns=['fecha', 'estacion', 'sede', 'bloque_inicio', 'hora_inicio', 'asistentes_metro']
                 ).to_csv(os.path.join(directorio, "eventos_masivos.csv"), index=False, encoding='utf-8-sig')
    print(f"Choques del Punto B: {len(registro_masivos)} eventos masivos; factores y calendario en {directorio}/")
archivo_fifo = os.path.join(os.path.dirname(args.salida) or ".", "verificacion_fifo.csv")
df_fifo.to_csv(archivo_fifo, index=False)
print(f"Verificación FIFO: {df_fifo['violaciones_fifo'].sum()} violaciones en {df_fifo['transiciones'].sum():,} "
      f"transiciones arco-bloque (caída máxima {df_fifo['caida_maxima_min'].max():.2f} min; "
      f"tope sin violar: {MINUTOS_BLOQUE} min). Detalle: {archivo_fifo}")

print("Simulación completada. Procesando dataset para la IA...")

df_ml = pd.DataFrame(datos_ml)
archivo_dataset = args.salida
df_ml.to_csv(archivo_dataset, index=False, encoding='utf-8-sig')

print(f"¡Dataset tabular (Snapshots) generado exitosamente con {len(df_ml)} registros de la red!")
print(f"Guardado en: {archivo_dataset}")
print(f"Filas con evento activo: {df_ml['hay_evento'].sum()} ({100*df_ml['hay_evento'].mean():.2f}%)")
print(f"Filas con desvío potencial > 0: {(df_ml['desvio_potencial_vc'] > 0).sum()}")
print(df_ml[df_ml['hay_evento'] == 1]['tipo_evento'].value_counts())
