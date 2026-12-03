"""Compara una NN y dos PINN en la adopción tecnológica."""

import csv
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from scipy.integrate import solve_ivp
import torch
from torch import nn


SEMILLA = 263
T = 24.0
MITAD = T / 2
ESTADO_INICIAL = np.array([0.10, 0.05])
R_TRADICIONAL, R_NUEVA, ALFA = 0.60, 0.45, 0.55
TAMANOS = (5, 10, 20, 50)
HORIZONTES = (T / 8, T / 4, T / 2)
N_COLOCACION = 240
N_EVALUACION = 1_000
EPOCAS = 4_000
EPOCAS_PILOTO = 1_000
TASA = 0.003
PESO_INICIAL = 10.0
CANDIDATOS_FISICA = (1.0, 4.0, 16.0)
CAPA = 32
SALIDA = Path(__file__).resolve().parent / "resultados"


@dataclass
class Observaciones:
    tiempos: np.ndarray
    valores: np.ndarray


@dataclass
class Entrenamiento:
    red: nn.Module
    segundos: float


def campo(s):
    """Comparte el campo entre RK45 y el residuo diferenciable."""
    x, y = s[..., 0], s[..., 1]
    mercado = 1 - x - y
    sustitucion = ALFA * x * y
    return R_TRADICIONAL * x * mercado - sustitucion, R_NUEVA * y * mercado + sustitucion


def referencia():
    def derivada(_tiempo, estado):
        return campo(estado)

    def maximo_tradicional(_tiempo, estado):
        return campo(estado)[0]

    maximo_tradicional.direction = -1
    sol = solve_ivp(
        derivada, (0.0, T), ESTADO_INICIAL, method="RK45",
        rtol=1e-8, atol=1e-10, dense_output=True, events=maximo_tradicional,
    )
    if not sol.success or sol.t_events[0].size != 1:
        raise RuntimeError(f"No se obtuvo la referencia con un máximo interior: {sol.message}")
    extremos = np.vstack((ESTADO_INICIAL, sol.y_events[0], sol.y[:, -1]))
    return sol, np.ptp(extremos, axis=0)


def generar_datos(sol, amplitudes):
    # Una coordenada racional identifica los nodos comunes entre mallas.
    mallas = {n: [Fraction(i, n - 1) for i in range(n)] for n in TAMANOS}
    unicos = sorted(set().union(*mallas.values()))
    rng = np.random.default_rng(SEMILLA)
    ruido = dict(zip(unicos, rng.normal(0, 0.02 * amplitudes, (len(unicos), 2))))
    datos = {}
    for n, fracciones in mallas.items():
        t = MITAD * np.array(fracciones, dtype=float)
        datos[n] = Observaciones(t, sol.sol(t).T + np.array([ruido[q] for q in fracciones]))
    return datos


class RedTiempo(nn.Module):
    def __init__(self):
        super().__init__()
        self.capas = nn.Sequential(
            nn.Linear(1, CAPA), nn.Tanh(),
            nn.Linear(CAPA, CAPA), nn.Tanh(),
            nn.Linear(CAPA, 2),
        ).double()

    def forward(self, t):
        return self.capas(2 * t / T - 1)


def columna(tiempos):
    return torch.as_tensor(tiempos, dtype=torch.float64).reshape(-1, 1)


def mse_vectorial(errores):
    return errores.square().sum(dim=1).mean()


def residuo_fisico(red, t):
    s = red(t)
    # Como las filas son independientes, derivar cada suma da la derivada por fila.
    derivadas = [
        torch.autograd.grad(s[:, k].sum(), t, create_graph=True)[0][:, 0]
        for k in range(s.shape[1])
    ]
    return torch.stack(derivadas, dim=1) - torch.stack(campo(s), dim=1)


def entrenar(inicializacion, datos, epocas, peso_fisico=0.0, fin_colocacion=None):
    red = RedTiempo()
    red.load_state_dict(inicializacion)
    optimizador = torch.optim.Adam(red.parameters(), lr=TASA)
    t_obs = columna(datos.tiempos)
    s_obs = torch.from_numpy(datos.valores)
    t_0 = columna([0.0])
    s_0 = torch.from_numpy(ESTADO_INICIAL[None, :])
    t_col = None
    if fin_colocacion is not None:
        t_col = columna(np.linspace(0.0, fin_colocacion, N_COLOCACION)).requires_grad_()

    inicio = perf_counter()
    for _ in range(epocas):
        optimizador.zero_grad(set_to_none=True)
        perdida = mse_vectorial(red(t_obs) - s_obs) + PESO_INICIAL * mse_vectorial(red(t_0) - s_0)
        if t_col is not None:
            t_col.grad = None
            perdida = perdida + peso_fisico * mse_vectorial(residuo_fisico(red, t_col))
        perdida.backward()
        optimizador.step()
    return Entrenamiento(red, perf_counter() - inicio)


@torch.no_grad()
def predecir(red, t):
    return red(columna(t)).numpy()


def error_normalizado(prediccion, objetivo, amplitudes):
    return np.sqrt(np.mean((prediccion - objetivo) ** 2, axis=0)) / amplitudes


def calibrar(inicializacion, datos, amplitudes):
    # Reserva cuatro observaciones ruidosas de la zona observada.
    validacion = np.arange(4, len(datos.tiempos), 5)
    indices = np.ones(len(datos.tiempos), dtype=bool)
    indices[validacion] = False
    ajuste = Observaciones(datos.tiempos[indices], datos.valores[indices])
    resultados = []
    for peso in CANDIDATOS_FISICA:
        piloto = entrenar(inicializacion, ajuste, EPOCAS_PILOTO, peso, T)
        pred = predecir(piloto.red, datos.tiempos[validacion])
        rmse = error_normalizado(pred, datos.valores[validacion], amplitudes)
        resultados.append((peso, *rmse, float(rmse.mean())))
        print(f"  λf={peso:g}: error medio de validación = {100 * rmse.mean():.3f} %", flush=True)
    return min(resultados, key=lambda fila: fila[-1])[0], resultados


def evaluar(red, sol, amplitudes, inicio, fin):
    if inicio == 0:
        puntos = np.linspace(inicio, fin, N_EVALUACION)
    else:
        puntos = np.linspace(inicio, fin, N_EVALUACION + 1)[1:]
    return error_normalizado(predecir(red, puntos), sol.sol(puntos).T, amplitudes)


def guardar_figuras(sol, datos, modelos):
    tiempos = np.linspace(0, T, 1_001)
    verdad = sol.sol(tiempos)
    fig, (ax, fase) = plt.subplots(1, 2, figsize=(7.2, 2.72), layout="constrained")
    ax.plot(tiempos, verdad[0], color="#16697a", label="Tradicional ($x$)")
    ax.plot(tiempos, verdad[1], color="#a24936", label="Nueva ($y$)")
    ax.set(xlabel="Tiempo (años)", ylabel="Cuota de población", xlim=(0, T), ylim=(0, 1.04))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.legend(loc="center right")
    ax.grid(alpha=0.22)
    fase.plot([0, 1, 0, 0], [0, 0, 1, 0], color="#9ca3af", linestyle="--", linewidth=1)
    fase.plot(*verdad, color="#16697a", linewidth=1.8)
    fase.scatter([0, 1, 0], [0, 0, 1], s=20, color="#24272e", zorder=3)
    fase.scatter(*ESTADO_INICIAL, s=25, color="#a24936", zorder=4)
    fase.annotate("Inicio", (0.10, 0.05), xytext=(12, 11), textcoords="offset points")
    fase.annotate("Equilibrio final", (0, 1), xytext=(15, -13), textcoords="offset points")
    fase.set(xlabel="Cuota tradicional, $x$", ylabel="Cuota nueva, $y$",
             xlim=(-0.045, 1.04), ylim=(-0.045, 1.06), aspect="equal")
    fase.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    fase.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    fase.grid(alpha=0.22)
    fig.savefig(SALIDA / "referencia.pdf", metadata={"CreationDate": None})
    plt.close(fig)

    fig, ejes = plt.subplots(1, 2, figsize=(7.2, 2.98), layout="constrained")
    estilos = [("#a24936", "--"), ("#16697a", "-."), ("#8056a0", ":")]
    predicciones = [predecir(m.red, tiempos) for m in modelos.values()]
    for k, ax in enumerate(ejes):
        ax.axvspan(MITAD, T, facecolor="#e9eef5", alpha=0.8, zorder=0)
        ax.plot(tiempos, verdad[k], color="#222629", linewidth=1.6, label="RK45")
        for nombre, pred, (color, estilo) in zip(modelos, predicciones, estilos):
            ax.plot(tiempos, pred[:, k], linestyle=estilo, color=color, linewidth=1.5, label=nombre)
        ax.scatter(datos.tiempos, datos.valores[:, k], facecolor="white", edgecolor="#252933",
                   linewidth=0.65, s=14, zorder=4, label="Observaciones")
        ax.axvline(MITAD, color="#667085", linewidth=0.7)
        ax.set(xlim=(0, T), xticks=[0, 6, 12, 18, 24], xlabel="Tiempo (años)",
               ylabel=("Cuota tradicional, $x$", "Cuota nueva, $y$")[k])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.grid(alpha=0.18)
    handles, etiquetas = ejes[0].get_legend_handles_labels()
    fig.legend(handles, etiquetas, loc="outside lower center", ncol=3)
    fig.savefig(SALIDA / "predicciones.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def guardar_csv(nombre, columnas, filas):
    with (SALIDA / nombre).open("w", encoding="utf-8", newline="") as archivo:
        writer = csv.writer(archivo, lineterminator="\n")
        writer.writerow(columnas)
        writer.writerows(filas)


def tex_numero(valor, decimales=2):
    return f"{valor:.{decimales}f}".replace(".", "{,}")


def tex_par(fracciones):
    x, y = [tex_numero(v * 100) for v in fracciones]
    return rf"$({x};\,{y})$"


def guardar_latex(sol, amplitudes, peso, calibracion, por_n, por_h, duraciones, local):
    datos = {
        "PesoFisica": tex_numero(peso, 0),
        "TiempoPico": tex_numero(sol.t_events[0][0]),
        "PicoTradicional": tex_numero(100 * sol.y_events[0][0, 0]),
        "TradicionalFinal": tex_numero(100 * sol.y[0, -1], 3),
        "NuevaFinal": tex_numero(100 * sol.y[1, -1], 3),
        "AmplitudTradicional": tex_numero(amplitudes[0], 4),
        "AmplitudNueva": tex_numero(amplitudes[1], 4),
        "TiempoLocal": tex_numero(local.segundos, 1),
        "CostoRelativo": tex_numero(duraciones[20]["PINN global"] / duraciones[20]["NN"], 1),
    }
    lineas = [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in datos.items()]
    fila_cantidad = []
    for n, errores in por_n.items():
        nn_er, pinn_er = errores["NN"], errores["PINN global"]
        celdas = [str(n), *(tex_par(par) for par in (*nn_er, *pinn_er)),
                  *(rf"${tex_numero(s, 1)}$" for s in duraciones[n].values())]
        fila_cantidad.append(" & ".join(celdas) + r" \\")
    fila_horizontes = [
        " & ".join([rotulo, *(tex_par(par) for par in errores.values())]) + r" \\"
        for rotulo, errores in por_h.items()
    ]
    fila_piloto = [
        " & ".join(rf"${tex_numero(v * 100 if i else v)}$" for i, v in enumerate(fila)) + r" \\"
        for fila in calibracion
    ]
    for nombre, filas in (
        ("FilasCantidad", fila_cantidad), ("FilasHorizontes", fila_horizontes),
        ("FilasCalibracion", fila_piloto),
    ):
        lineas.append(rf"\newcommand{{\{nombre}}}{{%" + "\n" + "\n".join(filas) + "\n}")
    (SALIDA / "cifras.tex").write_text(
        "% Generado por experimento.py\n" + "\n".join(lineas) + "\n", encoding="utf-8"
    )


def main():
    SALIDA.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEMILLA)
    inicializacion = RedTiempo().state_dict()
    sol, amplitudes = referencia()
    datos = generar_datos(sol, amplitudes)
    print(f"Semilla {SEMILLA} | RK45 | T={T:g} años | Amplitudes {amplitudes}", flush=True)
    print("Piloto de pesos con cuatro observaciones ruidosas reservadas:", flush=True)
    peso, calibracion = calibrar(inicializacion, datos[20], amplitudes)
    print(f"Peso de física seleccionado: {peso:g}. Entrenamientos finales:", flush=True)

    por_n, duraciones, modelos_veinte = {}, {}, {}
    for n in TAMANOS:
        por_n[n], duraciones[n] = {}, {}
        for nombre, kwargs in (("NN", {}), ("PINN global", {"fin_colocacion": T, "peso_fisico": peso})):
            modelo = entrenar(inicializacion, datos[n], EPOCAS, **kwargs)
            errores = tuple(evaluar(modelo.red, sol, amplitudes, a, b) for a, b in ((0, MITAD), (MITAD, T)))
            por_n[n][nombre] = errores
            duraciones[n][nombre] = modelo.segundos
            if n == 20:
                modelos_veinte[nombre] = modelo
            inter, extra = (np.round(100 * e, 3) for e in errores)
            print(f"  N={n:2} {nombre:11} {modelo.segundos:6.2f} s | {inter} % · {extra} %", flush=True)

    local = entrenar(inicializacion, datos[20], EPOCAS, peso, MITAD)
    modelos_veinte["PINN local"] = local
    print(f"  N=20 PINN local  {local.segundos:6.2f} s", flush=True)
    por_h = {
        "Interpolación": {k: evaluar(m.red, sol, amplitudes, 0, MITAD) for k, m in modelos_veinte.items()},
    }
    for h in HORIZONTES:
        por_h[f"{h:g}"] = {k: evaluar(m.red, sol, amplitudes, MITAD, MITAD + h) for k, m in modelos_veinte.items()}
        resumen = {k: np.round(e * 100, 3).tolist() for k, e in por_h[f"{h:g}"].items()}
        print(f"  Horizonte {h:g} años, errores en %: {resumen}", flush=True)

    guardar_csv(
        "errores_por_n.csv", ("n", "modelo", "int_x", "int_y", "ext_x", "ext_y", "segundos"),
        ((n, k, *e[0], *e[1], duraciones[n][k]) for n, modelos in por_n.items() for k, e in modelos.items()),
    )
    guardar_csv(
        "horizontes.csv", ("horizonte_anos", "modelo", "error_x", "error_y"),
        ((h, k, *e) for h, modelos in por_h.items() for k, e in modelos.items()),
    )
    guardar_csv(
        "calibracion.csv", ("lambda_f", "error_x", "error_y", "error_promedio"), calibracion,
    )
    guardar_csv(
        "observaciones.csv", ("n", "tiempo_anios", "x_observado", "y_observado"),
        ((n, t, *s) for n, d in datos.items() for t, s in zip(d.tiempos, d.valores)),
    )
    guardar_csv(
        "tiempos.csv", ("n", "modelo", "segundos"),
        [(n, k, s) for n, modelos in duraciones.items() for k, s in modelos.items()]
        + [(20, "PINN local", local.segundos)],
    )
    guardar_figuras(sol, datos[20], modelos_veinte)
    guardar_latex(sol, amplitudes, peso, calibracion, por_n, por_h, duraciones, local)
    print(f"Resultados guardados en {SALIDA}", flush=True)


if __name__ == "__main__":
    main()
