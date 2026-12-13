"""
Parámetros de la red compartidos por grafo_metro.py, simulador_congestion.py,
generador_sintetico_horario.py y app_interfaz.py (ver README.md, Sección 17).

Antes cada script repetía sus propias constantes; la gráfica ahora necesita la frecuencia
de cada línea para calcular la espera en andén de los transbordos, así que los datos de
operación viven aquí y todos los scripts leen los mismos valores.
"""
import re

# ====================================================================================
# IDENTIFICACIÓN DE LÍNEAS
# ====================================================================================
def linea_de_nodo(nodo_id):
    """El ID GTFS del andén trae 'L<línea>-' (p. ej. B_0200L9-PANTITLAN -> '9')."""
    m = re.search(r"L([0-9A-Za-z]+)[-_]", str(nodo_id))
    return m.group(1) if m else None

def misma_linea(u, v):
    lu = linea_de_nodo(u)
    return lu is not None and lu == linea_de_nodo(v)

# ====================================================================================
# OFERTA POR LÍNEA (antes en simulador_congestion.py; ver README.md, Sección 6.1)
# ====================================================================================
# Capacidad por sentido = trenes por hora × carros por tren × pasajeros por carro.
# - Trenes asignados por línea y capacidad por tren: STC, "Parque Vehicular"
#   (6 carros = 1,020 pasajeros, 9 carros = 1,530 -> 170 por carro).
# - Carros por tren: Líneas 4 y 6 = 6 carros; Línea 12 = 7; Línea A = 22 trenes de 9
#   carros + 11 de 6 (promedio 8); el resto, 9.
# - Disponibilidad: 256 de 394 trenes en servicio (STC vía transparencia, nov. 2024).
# - Intervalo mínimo: 2 minutos en hora pico (STC, preguntas frecuentes).
# La frecuencia por línea no se publica, así que se deriva: los trenes en servicio de la
# línea recorren un ciclo de ida y vuelta (2 × tiempo de recorrido de un sentido en el
# GTFS; sin tiempo de maniobra en terminales, que no está documentado).
PASAJEROS_POR_CARRO = 170
TRENES_POR_LINEA = {'1': 50, '2': 41, '3': 54, '4': 14, '5': 25, '6': 15, '7': 32,
                    '8': 30, '9': 34, 'A': 33, 'B': 36, '12': 30}
CARROS_POR_TREN = {'4': 6, '6': 6, '12': 7, 'A': 8}  # el resto: 9 carros
CARROS_POR_TREN_DEFECTO = 9
# Línea 12: sus trenes FE-10 (CAF) tienen carros más anchos que los del resto de la red, así
# que 170 pasajeros por carro la subestima (7 × 170 = 1,190). Se usa la capacidad por tren
# del fabricante, 1,471 pasajeros (ficha del FE-10; la prensa de 2011 citaba 1,680 y 1,900
# como cifras de proyecto). Corregido el 2026-12-12 al revisar la saturación de la línea,
# antes de correr el experimento de semillas (README.md, Sección 19.9).
PASAJEROS_POR_TREN = {'12': 1471}
DISPONIBILIDAD_TRENES = 256 / 394
INTERVALO_MINIMO_MIN = 2.0
# Los pasillos de transbordo no tienen dato de capacidad: conservan el supuesto anterior.
CAPACIDAD_TRANSBORDO_HORA = 35000

def tramos_por_linea(G):
    """
    Tramos físicos de cada línea como pares (u, v) con u < v, sin repetir el par por
    sentido. Excluye los transbordos, que unen dos líneas y no pertenecen a ninguna.
    Funciona igual con la gráfica dirigida que con una no dirigida.
    """
    tramos = {}
    for u, v in G.edges():
        if misma_linea(u, v):
            tramos.setdefault(linea_de_nodo(u), set()).add((u, v) if u <= v else (v, u))
    return {linea: sorted(pares) for linea, pares in tramos.items()}

def tiempo_tramo_min(G, u, v):
    """Tiempo de un tramo físico: promedio de los sentidos que existen en la gráfica."""
    tiempos = [G[a][b]['tiempo_minutos'] for a, b in ((u, v), (v, u))
               if G.has_edge(a, b) and 'tiempo_minutos' in G[a][b]]
    return sum(tiempos) / len(tiempos)

def trenes_por_hora_por_linea(G):
    """Trenes por hora y por sentido de cada línea, con el tope del intervalo mínimo."""
    trenes = {}
    for linea, tramos in tramos_por_linea(G).items():
        recorrido_min = sum(tiempo_tramo_min(G, u, v) for u, v in tramos)
        trenes_hora = TRENES_POR_LINEA[linea] * DISPONIBILIDAD_TRENES * 60 / (2 * recorrido_min)
        trenes[linea] = min(trenes_hora, 60 / INTERVALO_MINIMO_MIN)
    return trenes

def capacidad_sentido_por_linea(G):
    """Pasajeros por hora y por sentido de cada línea."""
    return {linea: trenes_hora * PASAJEROS_POR_TREN.get(
                linea, CARROS_POR_TREN.get(linea, CARROS_POR_TREN_DEFECTO) * PASAJEROS_POR_CARRO)
            for linea, trenes_hora in trenes_por_hora_por_linea(G).items()}

# ====================================================================================
# TRANSBORDOS (comentario D del asesor; ver README.md, Sección 17.3)
# ====================================================================================
# Costo de un transbordo = caminata entre andenes + espera media en el andén de la línea a
# la que se llega (la mitad del intervalo entre trenes de esa línea, suponiendo llegadas
# aleatorias de los usuarios). Antes era una constante de 5 min para toda la red.
#
# SUPUESTO por calibrar: no hay una fuente pública con los tiempos de caminata de cada
# correspondencia. Se distinguen dos clases. Las correspondencias que el asesor señaló como
# largas y conocidas (La Raza, Tacubaya, Pantitlán) más Atlalilco reciben 8 min; las demás,
# 3 min. Con la espera media (de 1 a 2.5 min según la línea) el costo total queda entre
# ~4 y ~10.5 min. Para afinarlo basta con editar este diccionario y regenerar la gráfica.
CAMINATA_TRANSBORDO_DEFECTO_MIN = 3.0
CAMINATA_TRANSBORDO_LARGO_MIN = {
    'La Raza': 8.0,
    'Tacubaya': 8.0,
    'Pantitlán': 8.0,
    'Atlalilco': 8.0,
}

def caminata_transbordo_min(nombre_estacion):
    return CAMINATA_TRANSBORDO_LARGO_MIN.get(nombre_estacion, CAMINATA_TRANSBORDO_DEFECTO_MIN)

def espera_media_anden_min(trenes_hora):
    """Mitad del intervalo entre trenes: espera media de quien llega al andén al azar."""
    return 0.5 * 60 / trenes_hora


# ====================================================================================
# NOMBRES DE ESTACIONES (afluencia del portal de datos abiertos -> gráfica GTFS)
# ====================================================================================
# Movido aquí desde generador_sintetico_horario.py para que calibracion_eod2017.py use
# la misma limpieza.
def limpiar_texto(texto):
    if isinstance(texto, str):
        try:
            return texto.encode("latin1").decode("utf-8")
        except:
            return texto
    return texto

# Nombres del CSV que no coinciden con los del grafo GTFS (grafo_base_metro.gexf). Sin
# este mapeo el simulador no encuentra el nodo de esas estaciones y descarta en silencio
# todos sus viajes (ver README.md, Sección 15).
ALIAS_ESTACIONES = {
    "Chapultepec": "Chapultepec ",
    "Etiopía/Plaza de la Transparencia": "Etiopía y Plaza de la Transparencia",
    "Ferrería/Arena Ciudad de México": "Ferrería y Arena Ciudad de México",
    "Garibaldi/Lagunilla": "Garibaldi y Lagunilla",
    "Gómez Farias": "Gómez Farías",
    "La Villa/Basílica": "La Villa y Basílica",
    "Niños Héroes": "Niños Héroes y  Poder Judicial CDMX",
    "Peñón Viejo": "Penón Viejo",
    "Peñón viejo": "Penón Viejo",
    "UAM-Azcapotzalco": "UAM Azcapotzalco",
    "Viveros/Derechos Humanos": "Viveros y  Derechos Humanos",
    "Zócalo/Tenochtitlan": "Zócalo",
}


def limpiar_estacion(nombre):
    """Nombre de estación del CSV de afluencia -> nombre en la gráfica GTFS."""
    nombre = limpiar_texto(nombre)
    return ALIAS_ESTACIONES.get(nombre, nombre)
