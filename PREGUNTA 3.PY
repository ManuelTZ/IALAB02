import sys
import random
import json
from collections import deque
from typing import List, Tuple, Optional, Set
from dataclasses import dataclass
from enum import Enum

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


class TipoBusqueda(Enum):
    DFS = ("Búsqueda en Profundidad (DFS)", "#E74C3C", "🔴")
    BFS = ("Búsqueda en Amplitud (BFS)", "#3498DB", "🔵")


@dataclass
class Paso:
    nodo: str
    visitados: Set[str]
    camino_actual: List[str]
    distancia: float
    paso_numero: int
    tiempo: float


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
        'nodo_final': '#9b59b6',
        'arista_normal': '#5d6d7e',
        'arista_visitada': '#ff4757',
    }


class GrafoDireccionado:
    def __init__(self):
        self.grafo = nx.DiGraph()
        self.aristas = {}

    def agregar_arista(self, origen: str, destino: str, peso: float = 1.0):
        self.grafo.add_edge(origen, destino, weight=peso)
        self.aristas[(origen, destino)] = peso

    def obtener_vecinos(self, nodo: str) -> List[str]:
        return list(self.grafo.successors(nodo))

    def obtener_peso(self, origen: str, destino: str) -> Optional[float]:
        return self.aristas.get((origen, destino))

    def obtener_nodos(self) -> List[str]:
        return list(self.grafo.nodes())

    def validar_nodos(self, inicio: str, fin: str) -> bool:
        nodos = self.obtener_nodos()
        return inicio in nodos and fin in nodos

    def limpiar(self):
        self.grafo = nx.DiGraph()
        self.aristas = {}

    def generar_aleatorio(self, cantidad_nodos=8, densidad=0.35, peso_min=1, peso_max=9):
        self.limpiar()

        nodos = [chr(65 + i) for i in range(cantidad_nodos)]

        for n in nodos:
            self.grafo.add_node(n)

        # aseguramos conectividad básica tipo árbol dirigido
        for i in range(1, cantidad_nodos):
            padre = random.randint(0, i - 1)
            peso = random.randint(peso_min, peso_max)
            self.agregar_arista(nodos[padre], nodos[i], peso)

        # agregamos aristas extra según densidad, sin ciclos simples hacia atrás
        posibles = []
        for i in range(cantidad_nodos):
            for j in range(i + 1, cantidad_nodos):
                if not self.grafo.has_edge(nodos[i], nodos[j]):
                    posibles.append((nodos[i], nodos[j]))

        random.shuffle(posibles)
        extras = int(len(posibles) * densidad * 0.35)

        for origen, destino in posibles[:extras]:
            peso = random.randint(peso_min, peso_max)
            self.agregar_arista(origen, destino, peso)


class MotorBusquedaAvanzado:
    def __init__(self, grafo: GrafoDireccionado):
        self.grafo = grafo
        self.pasos: List[Paso] = []

    def busqueda_profundidad(self, inicio: str, fin: str) -> Tuple[List[str], float]:
        self.pasos = []
        visitados = set()
        pila = [(inicio, [inicio], 0.0)]
        paso_num = 0

        while pila:
            nodo, camino, distancia = pila.pop()

            if nodo in visitados:
                continue

            visitados.add(nodo)
            paso_num += 1

            self.pasos.append(Paso(
                nodo=nodo,
                visitados=visitados.copy(),
                camino_actual=camino.copy(),
                distancia=distancia,
                paso_numero=paso_num,
                tiempo=float(paso_num)
            ))

            if nodo == fin:
                return camino, distancia

            for vecino in reversed(self.grafo.obtener_vecinos(nodo)):
                if vecino not in visitados:
                    peso = self.grafo.obtener_peso(nodo, vecino) or 1.0
                    pila.append((vecino, camino + [vecino], distancia + peso))

        return [], 0.0

    def busqueda_amplitud(self, inicio: str, fin: str) -> Tuple[List[str], float]:
        self.pasos = []
        visitados = set()
        cola = deque([(inicio, [inicio], 0.0)])
        paso_num = 0

        while cola:
            nodo, camino, distancia = cola.popleft()

            if nodo in visitados:
                continue

            visitados.add(nodo)
            paso_num += 1

            self.pasos.append(Paso(
                nodo=nodo,
                visitados=visitados.copy(),
                camino_actual=camino.copy(),
                distancia=distancia,
                paso_numero=paso_num,
                tiempo=float(paso_num)
            ))

            if nodo == fin:
                return camino, distancia

            for vecino in self.grafo.obtener_vecinos(nodo):
                if vecino not in visitados:
                    peso = self.grafo.obtener_peso(nodo, vecino) or 1.0
                    cola.append((vecino, camino + [vecino], distancia + peso))

        return [], 0.0


class VisualizadorGrafo2D:
    def __init__(self, tema):
        self.tema = tema

    def generar_grafo_2d(
        self,
        grafo: GrafoDireccionado,
        pasos: List[Paso] = None,
        indice_paso: int = 0,
        camino_final: List[str] = None,
        raiz: str = None
    ) -> go.Figure:
        if not grafo.obtener_nodos():
            return self._grafo_vacio()

        pos = self._layout_arbol(grafo, raiz=raiz)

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

        edge_x = []
        edge_y = []
        path_x = []
        path_y = []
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
                    arrowsize=1.5,
                    arrowwidth=2.0 if (origen, destino) in camino_edges else 1.5,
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

        peso_x = []
        peso_y = []
        peso_text = []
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

        node_x = []
        node_y = []
        node_text = []
        node_colors = []
        node_sizes = []

        for nodo in grafo.obtener_nodos():
            x, y = pos[nodo]
            node_x.append(x)
            node_y.append(y)
            node_text.append(f"<b>{nodo}</b>")

            if nodo == nodo_actual:
                node_colors.append(self.tema['nodo_actual'])
                node_sizes.append(46)
            elif nodo in camino_set:
                node_colors.append(self.tema['nodo_final'])
                node_sizes.append(40)
            elif nodo in nodos_visitados:
                node_colors.append(self.tema['nodo_visitado'])
                node_sizes.append(35)
            else:
                node_colors.append(self.tema['nodo_sin_visitar'])
                node_sizes.append(31)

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
                text="<b>Grafo Jerárquico 2D</b>",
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

    def _layout_arbol(self, grafo: GrafoDireccionado, raiz: str = None):
        G = grafo.grafo
        nodos = list(G.nodes())

        if not nodos:
            return {}

        if raiz is None or raiz not in nodos:
            candidatos_raiz = [n for n in nodos if G.in_degree(n) == 0]
            raiz = candidatos_raiz[0] if candidatos_raiz else nodos[0]

        niveles = {}
        cola = deque([(raiz, 0)])
        visitados = set()

        while cola:
            nodo, nivel = cola.popleft()
            if nodo in visitados:
                continue
            visitados.add(nodo)
            niveles[nodo] = nivel

            for vecino in G.successors(nodo):
                if vecino not in visitados:
                    cola.append((vecino, nivel + 1))

        nivel_max = max(niveles.values()) if niveles else 0
        restantes = [n for n in nodos if n not in niveles]
        for i, nodo in enumerate(restantes):
            niveles[nodo] = nivel_max + 1 + i

        por_nivel = {}
        for nodo, nivel in niveles.items():
            por_nivel.setdefault(nivel, []).append(nodo)

        for nivel in por_nivel:
            por_nivel[nivel].sort()

        pos = {}
        separacion_x = 3.8
        separacion_y = 2.6

        for nivel in sorted(por_nivel.keys()):
            grupo = por_nivel[nivel]
            total = len(grupo)
            for i, nodo in enumerate(grupo):
                x = (i - (total - 1) / 2) * separacion_x
                y = -nivel * separacion_y
                pos[nodo] = (x, y)

        return pos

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


class AplicacionAvanzada(QMainWindow):
    def __init__(self):
        super().__init__()

        self.tema_actual = Temas.OSCURO
        self.grafo = GrafoDireccionado()
        self.motor = MotorBusquedaAvanzado(self.grafo)
        self.visualizador = VisualizadorGrafo2D(self.tema_actual)

        self.metodo_seleccionado = None
        self.animacion_en_curso = False
        self.indice_paso = 0
        self.camino_resultado = []
        self.distancia_resultado = 0.0

        self.cantidad_nodos = 8
        self.densidad = 0.35

        self.timer_animacion = QTimer(self)
        self.timer_animacion.timeout.connect(self._avanzar_animacion)

        self.setWindowTitle("🚀 Sistema de Búsqueda en Grafos")
        self.setGeometry(100, 100, 1700, 950)
        self.setStyleSheet(self._generar_stylesheet())

        self._crear_interfaz()
        self._conectar_senales()
        self._actualizar_visualizacion()

    def _crear_interfaz(self):
        widget_central = QWidget()
        self.setCentralWidget(widget_central)

        layout_principal = QVBoxLayout()
        layout_principal.setContentsMargins(0, 0, 0, 0)
        layout_principal.setSpacing(0)

        topbar = self._crear_topbar()
        self.web_view = QWebEngineView()
        footer = self._crear_footer()

        layout_principal.addWidget(topbar)
        layout_principal.addWidget(self.web_view, 1)
        layout_principal.addWidget(footer)

        widget_central.setLayout(layout_principal)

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

        titulo = QLabel("🌐 BÚSQUEDA VISUAL EN GRAFOS")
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
        frame.setFixedHeight(90)
        frame.setStyleSheet(f"""
            background-color: {self.tema_actual['bg_secundario']};
            border-top: 1px solid {self.tema_actual['primario']};
        """)

        layout = QVBoxLayout()
        layout.setContentsMargins(20, 10, 20, 10)

        self.label_info = QLabel("Listo.")
        self.label_info.setStyleSheet(f"color: {self.tema_actual['texto_principal']}; font-size: 12pt;")
        layout.addWidget(self.label_info)

        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setStyleSheet(f"""
            QProgressBar {{
                background-color: {self.tema_actual['bg_card']};
                border: 1px solid {self.tema_actual['primario']};
                border-radius: 6px;
                color: white;
                text-align: center;
                padding: 2px;
            }}
            QProgressBar::chunk {{
                background-color: {self.tema_actual['primario']};
                border-radius: 4px;
            }}
        """)
        layout.addWidget(self.progress_bar)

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

        accion_regenerar = QAction("🔄 Regenerar con misma configuración", self)
        accion_regenerar.triggered.connect(self._generar_grafo)
        menu.addAction(accion_regenerar)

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
            densidad=self.densidad
        )
        self.motor = MotorBusquedaAvanzado(self.grafo)

        nodos = self.grafo.obtener_nodos()
        if len(nodos) >= 2:
            self.input_inicial.setText(nodos[0])
            self.input_final.setText(nodos[-1])

        self.progress_bar.setValue(0)
        self.label_metodo.setText("Grafo generado")
        self.label_metodo.setStyleSheet(f"color: {self.tema_actual['exito']}; font-weight: bold;")
        self.label_info.setText(
            f"Grafo aleatorio generado con {len(nodos)} nodos. Ingresa X e Y o usa los sugeridos."
        )
        self._actualizar_visualizacion()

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

        self.metodo_seleccionado = random.choice([TipoBusqueda.DFS, TipoBusqueda.BFS])

        if self.metodo_seleccionado == TipoBusqueda.DFS:
            camino, dist = self.motor.busqueda_profundidad(inicio, fin)
        else:
            camino, dist = self.motor.busqueda_amplitud(inicio, fin)

        self._animar_busqueda(camino, dist)

    def _animar_busqueda(self, camino, distancia):
        self.animacion_en_curso = True
        self.indice_paso = 0
        self.camino_resultado = camino
        self.distancia_resultado = distancia
        self.progress_bar.setValue(0)

        nombre_metodo, color, emoji = self.metodo_seleccionado.value
        self.label_metodo.setText(f"{emoji} {nombre_metodo}")
        self.label_metodo.setStyleSheet(
            f"color: white; background-color: {color}; padding: 8px 12px; border-radius: 8px;"
        )

        if not self.motor.pasos:
            self.animacion_en_curso = False
            self.label_info.setText("No hay pasos para animar.")
            return

        self.timer_animacion.start(1000)

    def _avanzar_animacion(self):
        raiz = self.input_inicial.text().strip().upper() or None

        if self.indice_paso >= len(self.motor.pasos):
            self.timer_animacion.stop()
            self.animacion_en_curso = False
            self.progress_bar.setValue(100)

            fig = self.visualizador.generar_grafo_2d(
                self.grafo,
                self.motor.pasos,
                max(0, len(self.motor.pasos) - 1),
                self.camino_resultado,
                raiz=raiz
            )
            self._mostrar_grafo(fig)

            if self.camino_resultado:
                self.label_info.setText(
                    f"Camino encontrado: {' → '.join(self.camino_resultado)} | "
                    f"Distancia: {self.distancia_resultado:.1f} | "
                    f"Nodos visitados: {len(self.motor.pasos)}"
                )
            else:
                self.label_info.setText("No se encontró camino entre los nodos seleccionados.")
            return

        paso = self.motor.pasos[self.indice_paso]

        fig = self.visualizador.generar_grafo_2d(
            self.grafo,
            self.motor.pasos,
            self.indice_paso,
            raiz=raiz
        )
        self._mostrar_grafo(fig)

        self.label_info.setText(
            f"Paso {paso.paso_numero}: visitando nodo {paso.nodo}"
        )

        progreso = int(((self.indice_paso + 1) / len(self.motor.pasos)) * 100)
        self.progress_bar.setValue(progreso)

        self.indice_paso += 1

    def _actualizar_visualizacion(self):
        raiz = self.input_inicial.text().strip().upper() or None
        fig = self.visualizador.generar_grafo_2d(self.grafo, raiz=raiz)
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
            QPushButton:hover {{
                opacity: 0.9;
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
    ventana = AplicacionAvanzada()
    ventana.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()