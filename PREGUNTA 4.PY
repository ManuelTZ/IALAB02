import sys
import json
import heapq
import random
import math
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Set

import networkx as nx
import plotly.graph_objects as go

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLineEdit, QPushButton, QLabel, QFrame, QProgressBar,
    QSpinBox, QDoubleSpinBox, QMenu, QAction
)
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QFont
from PyQt5.QtWebEngineWidgets import QWebEngineView


@dataclass
class PasoAStar:
    nodo: str
    visitados: Set[str]
    camino_actual: List[str]
    costo_g: float
    costo_h: float
    costo_f: float
    paso_numero: int


class Temas:
    OSCURO = {
        'bg_principal': '#0a0e27',
        'bg_secundario': '#141a2e',
        'bg_card': '#1d2440',
        'texto_principal': '#f0f4f8',
        'texto_secundario': '#a9b4c2',
        'primario': '#00d4ff',
        'primario_hover': '#30e3ff',
        'secundario': '#ff006e',
        'exito': '#00ff88',
        'advertencia': '#ffa502',
        'error': '#ff4757',
        'nodo_sin_visitar': '#4a90e2',
        'nodo_visitado': '#2ecc71',
        'nodo_actual': '#f39c12',
        'nodo_inicio': '#00c853',
        'nodo_final': '#9b59b6',
        'arista_normal': '#5d6d7e',
        'arista_visitada': '#ff4757',
    }


class GrafoDireccionado:
    def __init__(self):
        self.grafo = nx.DiGraph()
        self.aristas: Dict[Tuple[str, str], float] = {}
        self.posiciones: Dict[str, Tuple[float, float]] = {}
        self.raiz: Optional[str] = None

    def agregar_nodo(self, nodo: str, x: float, y: float):
        self.grafo.add_node(nodo)
        self.posiciones[nodo] = (x, y)

    def agregar_arista(self, origen: str, destino: str, peso: float):
        self.grafo.add_edge(origen, destino, weight=peso)
        self.aristas[(origen, destino)] = peso

    def obtener_vecinos(self, nodo: str) -> List[str]:
        return list(self.grafo.successors(nodo))

    def obtener_peso(self, origen: str, destino: str) -> Optional[float]:
        return self.aristas.get((origen, destino))

    def obtener_nodos(self) -> List[str]:
        return list(self.grafo.nodes())

    def obtener_posicion(self, nodo: str) -> Optional[Tuple[float, float]]:
        return self.posiciones.get(nodo)

    def validar_nodos(self, inicio: str, fin: str) -> bool:
        nodos = self.obtener_nodos()
        return inicio in nodos and fin in nodos

    def limpiar(self):
        self.grafo = nx.DiGraph()
        self.aristas = {}
        self.posiciones = {}
        self.raiz = None

    def distancia_euclidiana(self, a: str, b: str) -> float:
        xa, ya = self.posiciones[a]
        xb, yb = self.posiciones[b]
        return math.sqrt((xb - xa) ** 2 + (yb - ya) ** 2)

    def generar_aleatorio(
        self,
        cantidad_nodos: int = 8,
        densidad_extra: float = 0.35,
        factor_peso: float = 1.12
    ):
        self.limpiar()

        nodos = [chr(65 + i) for i in range(cantidad_nodos)]
        self.raiz = nodos[0]

        # 1) Crear niveles conectados desde una sola raíz
        niveles: Dict[int, List[str]] = {0: [self.raiz]}
        asignados = 1
        nivel = 1

        while asignados < cantidad_nodos:
            restantes = cantidad_nodos - asignados
            # cantidad variable por nivel
            tam = random.randint(1, min(3, restantes))
            grupo = nodos[asignados:asignados + tam]
            niveles[nivel] = grupo
            asignados += tam
            nivel += 1

        # 2) Posiciones aleatorias por nivel, no fijas
        sep_y = 3.5
        rango_x_base = 6.0

        for nivel, grupo in niveles.items():
            total = len(grupo)

            # centro aleatorio suave por nivel
            centro = random.uniform(-1.5, 1.5)

            # ancho crece con el nivel
            ancho = max(rango_x_base, total * 2.8)

            # posiciones x repartidas + jitter
            xs = []
            if total == 1:
                xs = [centro + random.uniform(-0.8, 0.8)]
            else:
                for i in range(total):
                    base_x = centro + ((i - (total - 1) / 2) * (ancho / max(1, total - 1)))
                    jitter = random.uniform(-0.9, 0.9)
                    xs.append(base_x + jitter)

            # mezclar para que no mantenga patrón fijo
            random.shuffle(xs)

            for nodo, x in zip(grupo, xs):
                y = -nivel * sep_y + random.uniform(-0.35, 0.35)
                self.agregar_nodo(nodo, x, y)

        # 3) Árbol base conectado: cada nodo de nivel > 0 tiene padre
        for nivel in range(1, len(niveles)):
            padres = niveles[nivel - 1]
            hijos = niveles[nivel]

            for hijo in hijos:
                padre = random.choice(padres)
                dist = self.distancia_euclidiana(padre, hijo)
                peso = round(max(1.0, dist * factor_peso), 2)
                self.agregar_arista(padre, hijo, peso)

        # 4) Aristas extra, pero solo entre niveles hacia adelante
        nivel_por_nodo = {}
        for nivel, grupo in niveles.items():
            for nodo in grupo:
                nivel_por_nodo[nodo] = nivel

        posibles = []
        for origen in nodos:
            for destino in nodos:
                if origen == destino:
                    continue
                if nivel_por_nodo[destino] > nivel_por_nodo[origen]:
                    if not self.grafo.has_edge(origen, destino):
                        posibles.append((origen, destino))

        random.shuffle(posibles)
        cantidad_extras = int(len(posibles) * densidad_extra * 0.22)

        for origen, destino in posibles[:cantidad_extras]:
            dist = self.distancia_euclidiana(origen, destino)
            peso = round(max(1.0, dist * random.uniform(1.0, 1.28)), 2)
            self.agregar_arista(origen, destino, peso)

    def camino_existe(self, inicio: str, fin: str) -> bool:
        try:
            return nx.has_path(self.grafo, inicio, fin)
        except Exception:
            return False


class MotorBusquedaAStar:
    def __init__(self, grafo: GrafoDireccionado):
        self.grafo = grafo
        self.pasos: List[PasoAStar] = []

    def heuristica(self, actual: str, objetivo: str) -> float:
        return self.grafo.distancia_euclidiana(actual, objetivo)

    def buscar(self, inicio: str, fin: str) -> Tuple[List[str], float]:
        self.pasos = []

        abiertos = []
        h0 = self.heuristica(inicio, fin)
        heapq.heappush(abiertos, (h0, 0.0, inicio, [inicio]))

        mejor_g: Dict[str, float] = {inicio: 0.0}
        cerrados: Set[str] = set()
        paso_num = 0

        while abiertos:
            f_actual, g_actual, nodo_actual, camino_actual = heapq.heappop(abiertos)

            if nodo_actual in cerrados:
                continue

            cerrados.add(nodo_actual)
            paso_num += 1

            h_actual = self.heuristica(nodo_actual, fin)

            self.pasos.append(PasoAStar(
                nodo=nodo_actual,
                visitados=cerrados.copy(),
                camino_actual=camino_actual.copy(),
                costo_g=g_actual,
                costo_h=h_actual,
                costo_f=f_actual,
                paso_numero=paso_num
            ))

            if nodo_actual == fin:
                return camino_actual, g_actual

            for vecino in self.grafo.obtener_vecinos(nodo_actual):
                peso = self.grafo.obtener_peso(nodo_actual, vecino)
                if peso is None:
                    continue

                nuevo_g = g_actual + peso

                if vecino not in mejor_g or nuevo_g < mejor_g[vecino]:
                    mejor_g[vecino] = nuevo_g
                    nuevo_h = self.heuristica(vecino, fin)
                    nuevo_f = nuevo_g + nuevo_h
                    heapq.heappush(
                        abiertos,
                        (nuevo_f, nuevo_g, vecino, camino_actual + [vecino])
                    )

        return [], 0.0


class VisualizadorGrafo2D:
    def __init__(self, tema):
        self.tema = tema

    def generar(
        self,
        grafo: GrafoDireccionado,
        pasos: List[PasoAStar] = None,
        indice_paso: int = 0,
        camino_final: List[str] = None,
        nodo_inicio: str = None,
        nodo_fin: str = None
    ) -> go.Figure:
        if not grafo.obtener_nodos():
            return self._grafo_vacio()

        pos = grafo.posiciones

        if pasos and indice_paso < len(pasos):
            paso = pasos[indice_paso]
            nodos_visitados = paso.visitados
            nodo_actual = paso.nodo
        else:
            nodos_visitados = set()
            nodo_actual = None

        camino_set = set(camino_final) if camino_final else set()
        camino_edges = set()
        if camino_final and len(camino_final) > 1:
            for i in range(len(camino_final) - 1):
                camino_edges.add((camino_final[i], camino_final[i + 1]))

        edge_x, edge_y = [], []
        path_x, path_y = [], []
        annotations = []

        for origen, destino in grafo.grafo.edges():
            x0, y0 = pos[origen]
            x1, y1 = pos[destino]

            if (origen, destino) in camino_edges:
                path_x.extend([x0, x1, None])
                path_y.extend([y0, y1, None])
            else:
                edge_x.extend([x0, x1, None])
                edge_y.extend([y0, y1, None])

            annotations.append(
                dict(
                    ax=x0, ay=y0,
                    x=x1, y=y1,
                    xref='x', yref='y',
                    axref='x', ayref='y',
                    showarrow=True,
                    arrowhead=3,
                    arrowsize=1.4,
                    arrowwidth=2.0 if (origen, destino) in camino_edges else 1.4,
                    arrowcolor=self.tema['arista_visitada'] if (origen, destino) in camino_edges else self.tema['arista_normal'],
                    opacity=0.95
                )
            )

        edge_trace = go.Scatter(
            x=edge_x,
            y=edge_y,
            mode='lines',
            line=dict(color=self.tema['arista_normal'], width=2),
            hoverinfo='none',
            showlegend=False
        )

        path_trace = go.Scatter(
            x=path_x,
            y=path_y,
            mode='lines',
            line=dict(color=self.tema['arista_visitada'], width=5),
            hoverinfo='none',
            showlegend=False
        )

        peso_x, peso_y, peso_text = [], [], []
        for origen, destino in grafo.grafo.edges():
            x0, y0 = pos[origen]
            x1, y1 = pos[destino]
            peso_x.append((x0 + x1) / 2)
            peso_y.append((y0 + y1) / 2)
            peso_text.append(str(grafo.obtener_peso(origen, destino)))

        peso_trace = go.Scatter(
            x=peso_x,
            y=peso_y,
            mode='text',
            text=peso_text,
            textfont=dict(size=11, color="#ffffff"),
            hoverinfo='none',
            showlegend=False
        )

        node_x, node_y, node_text, node_colors, node_sizes = [], [], [], [], []

        for nodo in grafo.obtener_nodos():
            x, y = pos[nodo]
            node_x.append(x)
            node_y.append(y)
            node_text.append(f"<b>{nodo}</b>")

            if nodo == nodo_actual:
                node_colors.append(self.tema['nodo_actual'])
                node_sizes.append(46)
            elif nodo == nodo_inicio:
                node_colors.append(self.tema['nodo_inicio'])
                node_sizes.append(40)
            elif nodo == nodo_fin:
                node_colors.append(self.tema['nodo_final'])
                node_sizes.append(40)
            elif nodo in camino_set:
                node_colors.append(self.tema['nodo_final'])
                node_sizes.append(38)
            elif nodo in nodos_visitados:
                node_colors.append(self.tema['nodo_visitado'])
                node_sizes.append(34)
            else:
                node_colors.append(self.tema['nodo_sin_visitar'])
                node_sizes.append(30)

        node_trace = go.Scatter(
            x=node_x,
            y=node_y,
            mode='markers+text',
            text=node_text,
            textposition='middle center',
            textfont=dict(size=13, color='white'),
            marker=dict(
                size=node_sizes,
                color=node_colors,
                line=dict(color='white', width=2),
                opacity=0.98
            ),
            hovertext=[f"Nodo: {n}" for n in grafo.obtener_nodos()],
            hoverinfo='text',
            showlegend=False
        )

        fig = go.Figure(data=[edge_trace, path_trace, peso_trace, node_trace])

        fig.update_layout(
            title=dict(
                text="<b>Búsqueda Informada A* con Heurística Euclidiana</b>",
                font=dict(size=22, color=self.tema['primario'])
            ),
            paper_bgcolor=self.tema['bg_principal'],
            plot_bgcolor=self.tema['bg_principal'],
            annotations=annotations,
            xaxis=dict(visible=False, showgrid=False, zeroline=False),
            yaxis=dict(visible=False, showgrid=False, zeroline=False, scaleanchor="x", scaleratio=1),
            margin=dict(l=20, r=20, t=60, b=20),
            showlegend=False
        )

        return fig

    def _grafo_vacio(self):
        fig = go.Figure()
        fig.add_annotation(
            text='Presiona "Generar grafo"',
            xref='paper',
            yref='paper',
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=24, color=self.tema['texto_secundario'])
        )
        fig.update_layout(
            paper_bgcolor=self.tema['bg_principal'],
            plot_bgcolor=self.tema['bg_principal'],
            xaxis_visible=False,
            yaxis_visible=False
        )
        return fig


class AplicacionAStarAleatoria(QMainWindow):
    def __init__(self):
        super().__init__()

        self.tema_actual = Temas.OSCURO
        self.grafo = GrafoDireccionado()
        self.motor = MotorBusquedaAStar(self.grafo)
        self.visualizador = VisualizadorGrafo2D(self.tema_actual)

        self.animacion_en_curso = False
        self.indice_paso = 0
        self.camino_resultado = []
        self.distancia_resultado = 0.0

        self.cantidad_nodos = 8
        self.densidad = 0.35

        self.timer_animacion = QTimer(self)
        self.timer_animacion.timeout.connect(self._avanzar_animacion)

        self.setWindowTitle("🚀 A* con Heurística Real")
        self.setGeometry(100, 70, 1700, 950)
        self.setStyleSheet(self._generar_stylesheet())

        self._crear_interfaz()
        self._conectar_senales()
        self._actualizar_visualizacion()

    def _crear_interfaz(self):
        central = QWidget()
        self.setCentralWidget(central)

        layout_principal = QVBoxLayout()
        layout_principal.setContentsMargins(0, 0, 0, 0)
        layout_principal.setSpacing(0)

        topbar = self._crear_topbar()
        self.web_view = QWebEngineView()
        footer = self._crear_footer()

        layout_principal.addWidget(topbar)
        layout_principal.addWidget(self.web_view, 1)
        layout_principal.addWidget(footer)

        central.setLayout(layout_principal)

    def _crear_topbar(self):
        frame = QFrame()
        frame.setFixedHeight(110)
        frame.setStyleSheet(f"""
            background-color: {self.tema_actual['bg_secundario']};
            border-bottom: 2px solid {self.tema_actual['primario']};
        """)

        layout = QHBoxLayout()
        layout.setContentsMargins(20, 15, 20, 15)
        layout.setSpacing(14)

        titulo = QLabel("🌐 A* CON HEURÍSTICA EUCLIDIANA")
        titulo.setFont(QFont("Segoe UI", 18, QFont.Bold))
        titulo.setStyleSheet(f"color: {self.tema_actual['primario']};")
        layout.addWidget(titulo)

        layout.addSpacing(25)

        self.btn_generar = QPushButton("🎲 Generar grafo")
        self.btn_generar.setMinimumHeight(48)
        self.btn_generar.setStyleSheet(self._estilo_boton_primario())
        layout.addWidget(self.btn_generar)

        self.input_inicial = QLineEdit()
        self.input_inicial.setPlaceholderText("Nodo X")
        self.input_inicial.setFixedWidth(110)
        self.input_inicial.setStyleSheet(self._estilo_input())
        layout.addWidget(self.input_inicial)

        self.input_final = QLineEdit()
        self.input_final.setPlaceholderText("Nodo Y")
        self.input_final.setFixedWidth(110)
        self.input_final.setStyleSheet(self._estilo_input())
        layout.addWidget(self.input_final)

        self.btn_buscar = QPushButton("🚀 Iniciar búsqueda")
        self.btn_buscar.setMinimumHeight(48)
        self.btn_buscar.setStyleSheet(self._estilo_boton_buscar())
        layout.addWidget(self.btn_buscar)

        self.btn_menu = QPushButton("⋮")
        self.btn_menu.setFixedSize(46, 46)
        self.btn_menu.setStyleSheet(self._estilo_boton_menu())
        layout.addWidget(self.btn_menu)

        layout.addStretch()

        self.label_metodo = QLabel("Genera un grafo para comenzar")
        self.label_metodo.setFont(QFont("Segoe UI", 12, QFont.Bold))
        self.label_metodo.setStyleSheet(f"color: {self.tema_actual['texto_secundario']};")
        layout.addWidget(self.label_metodo)

        frame.setLayout(layout)
        return frame

    def _crear_footer(self):
        frame = QFrame()
        frame.setFixedHeight(95)
        frame.setStyleSheet(f"""
            background-color: {self.tema_actual['bg_secundario']};
            border-top: 1px solid {self.tema_actual['primario']};
        """)

        layout = QVBoxLayout()
        layout.setContentsMargins(20, 10, 20, 10)

        self.label_info = QLabel("Listo.")
        self.label_info.setStyleSheet(f"color: {self.tema_actual['texto_principal']}; font-size: 12pt;")
        layout.addWidget(self.label_info)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        self.progress.setStyleSheet(f"""
            QProgressBar {{
                background-color: {self.tema_actual['bg_card']};
                border: 1px solid {self.tema_actual['primario']};
                border-radius: 6px;
                color: white;
                text-align: center;
            }}
            QProgressBar::chunk {{
                background-color: {self.tema_actual['primario']};
            }}
        """)
        layout.addWidget(self.progress)

        frame.setLayout(layout)
        return frame

    def _conectar_senales(self):
        self.btn_generar.clicked.connect(self._generar_grafo)
        self.btn_buscar.clicked.connect(self._iniciar_busqueda)
        self.btn_menu.clicked.connect(self._mostrar_menu_config)

    def _mostrar_menu_config(self):
        menu = QMenu(self)
        menu.setStyleSheet(f"""
            QMenu {{
                background-color: {self.tema_actual['bg_card']};
                color: {self.tema_actual['texto_principal']};
                border: 1px solid {self.tema_actual['primario']};
                padding: 6px;
            }}
            QMenu::item:selected {{
                background-color: {self.tema_actual['primario']};
                color: black;
            }}
        """)

        accion_conf = QAction("⚙️ Configuración manual", self)
        accion_conf.triggered.connect(self._abrir_panel_configuracion)
        menu.addAction(accion_conf)

        accion_reintentar = QAction("🎯 Regenerar hasta que exista camino X→Y", self)
        accion_reintentar.triggered.connect(self._regenerar_hasta_camino)
        menu.addAction(accion_reintentar)

        menu.exec_(self.btn_menu.mapToGlobal(self.btn_menu.rect().bottomLeft()))

    def _abrir_panel_configuracion(self):
        self.ventana_config = QFrame(self)
        self.ventana_config.setWindowFlags(Qt.Dialog)
        self.ventana_config.setStyleSheet(f"""
            QFrame {{
                background-color: {self.tema_actual['bg_secundario']};
                border: 2px solid {self.tema_actual['primario']};
                border-radius: 12px;
            }}
            QLabel {{
                color: {self.tema_actual['texto_principal']};
                font-size: 11pt;
            }}
        """)
        self.ventana_config.resize(320, 220)
        self.ventana_config.setWindowTitle("Configuración manual")

        layout = QVBoxLayout()
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        titulo = QLabel("⚙️ Configuración manual")
        titulo.setFont(QFont("Segoe UI", 13, QFont.Bold))
        titulo.setStyleSheet(f"color: {self.tema_actual['primario']};")
        layout.addWidget(titulo)

        lbl_nodos = QLabel("Cantidad de nodos")
        layout.addWidget(lbl_nodos)

        self.spin_nodos = QSpinBox()
        self.spin_nodos.setRange(4, 15)
        self.spin_nodos.setValue(self.cantidad_nodos)
        self.spin_nodos.setStyleSheet(self._estilo_input())
        layout.addWidget(self.spin_nodos)

        lbl_densidad = QLabel("Densidad extra")
        layout.addWidget(lbl_densidad)

        self.spin_densidad = QDoubleSpinBox()
        self.spin_densidad.setRange(0.0, 1.0)
        self.spin_densidad.setSingleStep(0.05)
        self.spin_densidad.setValue(self.densidad)
        self.spin_densidad.setStyleSheet(self._estilo_input())
        layout.addWidget(self.spin_densidad)

        btn_guardar = QPushButton("Guardar")
        btn_guardar.setStyleSheet(self._estilo_boton_primario())
        btn_guardar.clicked.connect(self._guardar_configuracion)
        layout.addWidget(btn_guardar)

        self.ventana_config.setLayout(layout)
        self.ventana_config.show()

    def _guardar_configuracion(self):
        self.cantidad_nodos = self.spin_nodos.value()
        self.densidad = self.spin_densidad.value()
        self.label_info.setText(
            f"Configuración guardada: {self.cantidad_nodos} nodos, densidad {self.densidad:.2f}"
        )
        self.ventana_config.close()

    def _generar_grafo(self):
        if self.animacion_en_curso:
            self.timer_animacion.stop()
            self.animacion_en_curso = False

        self.grafo.generar_aleatorio(
            cantidad_nodos=self.cantidad_nodos,
            densidad_extra=self.densidad
        )
        self.motor = MotorBusquedaAStar(self.grafo)

        nodos = self.grafo.obtener_nodos()
        if len(nodos) >= 2:
            self.input_inicial.setText(nodos[0])
            self.input_final.setText(nodos[-1])

        self.progress.setValue(0)
        self.label_metodo.setText("A* listo con heurística real")
        self.label_metodo.setStyleSheet(f"color: {self.tema_actual['exito']}; font-weight: bold;")
        self.label_info.setText(
            f"Grafo generado con {len(nodos)} nodos conectados desde una sola raíz y posiciones aleatorias."
        )
        self._actualizar_visualizacion()

    def _regenerar_hasta_camino(self):
        inicio = self.input_inicial.text().strip().upper()
        fin = self.input_final.text().strip().upper()

        if not inicio or not fin:
            self.label_info.setText("Primero define nodo X y nodo Y.")
            return

        for _ in range(100):
            self.grafo.generar_aleatorio(
                cantidad_nodos=self.cantidad_nodos,
                densidad_extra=self.densidad
            )
            if inicio in self.grafo.obtener_nodos() and fin in self.grafo.obtener_nodos():
                if self.grafo.camino_existe(inicio, fin):
                    self.motor = MotorBusquedaAStar(self.grafo)
                    self._actualizar_visualizacion()
                    self.label_info.setText(f"Se regeneró un grafo donde sí existe camino de {inicio} a {fin}.")
                    return

        self.label_info.setText("No se pudo generar un grafo con camino tras varios intentos.")

    def _iniciar_busqueda(self):
        if self.animacion_en_curso:
            return

        if not self.grafo.obtener_nodos():
            self.label_info.setText("Primero genera un grafo.")
            return

        inicio = self.input_inicial.text().strip().upper()
        fin = self.input_final.text().strip().upper()

        if not inicio or not fin:
            self.label_info.setText("Ingresa nodo X y nodo Y.")
            return

        if not self.grafo.validar_nodos(inicio, fin):
            self.label_info.setText("Los nodos ingresados no existen en el grafo.")
            return

        camino, dist = self.motor.buscar(inicio, fin)
        self._animar(camino, dist)

    def _animar(self, camino: List[str], distancia: float):
        self.animacion_en_curso = True
        self.indice_paso = 0
        self.camino_resultado = camino
        self.distancia_resultado = distancia
        self.progress.setValue(0)

        self.label_metodo.setText("🧠 A* guiado por heurística")
        self.label_metodo.setStyleSheet(
            f"color: white; background-color: {self.tema_actual['secundario']}; padding: 8px 12px; border-radius: 8px;"
        )

        if not self.motor.pasos:
            self.animacion_en_curso = False
            self.label_info.setText("No hay pasos para animar.")
            return

        self.timer_animacion.start(1000)

    def _avanzar_animacion(self):
        inicio = self.input_inicial.text().strip().upper() or None
        fin = self.input_final.text().strip().upper() or None

        if self.indice_paso >= len(self.motor.pasos):
            self.timer_animacion.stop()
            self.animacion_en_curso = False
            self.progress.setValue(100)

            fig = self.visualizador.generar(
                self.grafo,
                self.motor.pasos,
                max(0, len(self.motor.pasos) - 1),
                self.camino_resultado,
                nodo_inicio=inicio,
                nodo_fin=fin
            )
            self._mostrar_grafo(fig)

            if self.camino_resultado:
                self.label_info.setText(
                    f"✅ Camino mínimo: {' → '.join(self.camino_resultado)} | "
                    f"Distancia total: {self.distancia_resultado:.2f} | "
                    f"Pasos: {len(self.motor.pasos)}"
                )
            else:
                self.label_info.setText("❌ No se encontró camino.")
            return

        paso = self.motor.pasos[self.indice_paso]

        fig = self.visualizador.generar(
            self.grafo,
            self.motor.pasos,
            self.indice_paso,
            nodo_inicio=inicio,
            nodo_fin=fin
        )
        self._mostrar_grafo(fig)

        self.label_info.setText(
            f"Paso {paso.paso_numero}: nodo {paso.nodo} | g={paso.costo_g:.2f} | h={paso.costo_h:.2f} | f={paso.costo_f:.2f}"
        )

        progreso = int(((self.indice_paso + 1) / len(self.motor.pasos)) * 100)
        self.progress.setValue(progreso)
        self.indice_paso += 1

    def _actualizar_visualizacion(self):
        inicio = self.input_inicial.text().strip().upper() or None
        fin = self.input_final.text().strip().upper() or None

        fig = self.visualizador.generar(
            self.grafo,
            nodo_inicio=inicio,
            nodo_fin=fin
        )
        self._mostrar_grafo(fig)

    def _mostrar_grafo(self, fig):
        fig_dict = fig.to_plotly_json()
        data_json = json.dumps(fig_dict["data"])
        layout_json = json.dumps(fig_dict["layout"])

        html = f"""
        <html>
        <head>
            <meta charset="utf-8">
            <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
        </head>
        <body style="margin:0; background-color:{self.tema_actual['bg_principal']}; overflow:hidden;">
            <div id="plot" style="width:100vw; height:100vh;"></div>
            <script>
                const data = {data_json};
                const layout = {layout_json};
                Plotly.newPlot('plot', data, layout, {{
                    responsive: true,
                    displayModeBar: false
                }});
            </script>
        </body>
        </html>
        """
        self.web_view.setHtml(html)

    def _estilo_input(self):
        return f"""
            QLineEdit, QSpinBox, QDoubleSpinBox {{
                background-color: {self.tema_actual['bg_card']};
                border: 2px solid {self.tema_actual['primario']};
                border-radius: 8px;
                padding: 8px;
                color: {self.tema_actual['texto_principal']};
                font-size: 11pt;
            }}
        """

    def _estilo_boton_primario(self):
        return f"""
            QPushButton {{
                background-color: {self.tema_actual['primario']};
                color: black;
                border: none;
                border-radius: 10px;
                padding: 10px 16px;
                font-weight: bold;
                font-size: 11pt;
            }}
            QPushButton:hover {{
                background-color: {self.tema_actual['primario_hover']};
            }}
        """

    def _estilo_boton_buscar(self):
        return f"""
            QPushButton {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 {self.tema_actual['secundario']},
                    stop:1 {self.tema_actual['error']});
                color: white;
                border: none;
                border-radius: 10px;
                padding: 10px 18px;
                font-weight: bold;
                font-size: 11pt;
            }}
        """

    def _estilo_boton_menu(self):
        return f"""
            QPushButton {{
                background-color: {self.tema_actual['bg_card']};
                color: {self.tema_actual['texto_principal']};
                border: 2px solid {self.tema_actual['primario']};
                border-radius: 12px;
                font-size: 20px;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background-color: {self.tema_actual['primario']};
                color: black;
            }}
        """

    def _generar_stylesheet(self):
        return f"""
            QMainWindow, QWidget, QFrame {{
                background-color: {self.tema_actual['bg_principal']};
                color: {self.tema_actual['texto_principal']};
            }}
            QLabel {{
                color: {self.tema_actual['texto_principal']};
            }}
        """


def main():
    app = QApplication(sys.argv)
    ventana = AplicacionAStarAleatoria()
    ventana.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()