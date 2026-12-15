# Problema inverso lineal: recuperación de una función a partir de su integral

Proyecto final del curso de **Análisis Numérico** (Universidad Nacional de Colombia — Sede Bogotá).

> **Resultado principal:** El informe final completo del proyecto se encuentra en [`informe/Informe_Proyecto_Numerico.pdf`](informe/Informe_Proyecto_Numerico.pdf) (10 páginas), donde se presentan el marco teórico, las demostraciones algebraicas y numéricas, las figuras experimentales y el análisis comparativo de resultados.

**Integrantes:**
- Alan Ryan Cheyne Gómez (`acheyne@unal.edu.co`)
- Ana María Escobar Roa (`anescobarr@unal.edu.co`)
- Jose Fernando Ruiz Saiz (`joruizsa@unal.edu.co`)

---

## 1. Objetivos del proyecto

El proyecto estudia el problema inverso lineal en dimensión finita $\mathbf{d} = \mathbf{G}\mathbf{m} + \boldsymbol{\eta}$ aplicado a la recuperación de una función $m(x)$ en $[a, b]$ a partir de observaciones ruidosas de su integral acumulada (ecuación integral de Volterra de primer tipo):

$$d(x) = \int_a^x m(z)\,dz \qquad \Longrightarrow \qquad m(x) = d'(x).$$

Los objetivos específicos son:
1. **Modelado y discretización:** Construir el operador integral discretizado mediante sumas de Riemann ($\mathbf{G} = h\mathbf{T}$), demostrar su invertibilidad algebraica ($\det\mathbf{G} = h^N \neq 0$) y deducir su inversa exacta $\mathbf{G}^{-1}$ (diferencias finitas hacia atrás).
2. **Análisis de mal condicionamiento y error:** Explicar mediante cotas de error ($\mathcal{O}(h) + \mathcal{O}(\epsilon/h)$), cancelación sustractiva y descomposición en valores singulares (SVD) por qué la inversión directa ($\mathbf{G}^{-1}\mathbf{d}$, $\mathbf{PA}=\mathbf{LU}$ y eliminación gaussiana sin pivoteo) falla al refinar la malla cuando hay ruido.
3. **Estabilización y regularización:** Implementar y comparar **SVD truncada (TSVD)** y **regularización de Tikhonov** ($\mathbf{L}=\mathbf{I}$ y $\mathbf{L}=\mathbf{D}_1$), eligiendo los parámetros de regularización mediante el **principio de discrepancia de Morozov** y el **codo de la curva en L**.
4. **Validación rigurosa:** Evaluar los métodos sobre datos sintéticos evitando el *crimen inverso* (calculando analíticamente $d(x)$) tanto en funciones suaves ($m_1$) como en funciones con discontinuidades ($m_2$).

---

## 2. Estructura del proyecto y contenidos

```text
ProyectoNumerico/
├── README.md                                 # Este archivo (guía general y estructura)
├── Propuesta_Proyecto_Numérico.pdf           # Propuesta preliminar aprobada del proyecto
├── AsesoriaCarlos.txt                        # Notas de asesoría con el grupo de problemas inversos
│
├── informe/
│   ├── Informe_Proyecto_Numerico.tex         # Fuente LaTeX del informe final
│   └── Informe_Proyecto_Numerico.pdf         # Informe final compilado (10 páginas; resultado principal)
│
├── proyecto_problemas_inversos.ipynb         # Cuaderno Jupyter interactivo (teoría + código + gráficas)
│
├── src/
│   ├── inverse_integral.py                   # Módulo principal: matrices, solvers directos, TSVD y Tikhonov
│   ├── run_experiments.py                    # Script que ejecuta los 6 experimentos y genera figuras/métricas
│   └── build_notebook.py                     # Script generador del cuaderno Jupyter
│
├── tests/
│   └── test_inverse_integral.py              # Pruebas unitarias y de verificación numérica
│
├── figures/
│   ├── fig1_condicionamiento_espectro.png    # Crecimiento de kappa_2(G) ~ O(1/h) y espectro singular
│   ├── fig2_inversion_directa_fallo.png      # Fallo de inversión directa y competencia O(h) vs O(eps/h)
│   ├── fig3_picard_y_filtros.png             # Condición discreta de Picard y factores de filtro
│   ├── fig4_tsvd_y_tikhonov_m1.png           # Reconstrucciones de m1(x) y error puntual absoluto
│   ├── fig5_curva_L_y_morozov.png            # Curva en L (codo) y principio de discrepancia de Morozov
│   └── fig6_comparacion_m2_y_sensibilidad.png# Reconstrucción de m2(x) y sensibilidad al nivel de ruido
│
├── results/
│   └── summary.json                          # Resultados cuantitativos completos de los experimentos
│
└── Material de referencia (grupo de investigación):
    ├── Introducci´on a problemas inversos.pdf
    ├── Introduccion_a_problemas_inversos.ipynb
    └── Deconvolucion.jl
```

### Descripción de los componentes principales
- **`src/inverse_integral.py`**: Contiene toda la implementación numérica modular:
  - Construcción de $\mathbf{G} = h\mathbf{T}$, $\mathbf{G}^{-1}$ y matrices de diferenciación $\mathbf{D}_1, \mathbf{D}_2$.
  - Solucionadores directos: inversa explícita, `PA = LU` (`scipy.linalg.lu_factor`/`lu_solve`) y eliminación gaussiana sin pivoteo.
  - `solve_tsvd` y `select_k_morozov`.
  - `solve_tikhonov` (vía filtros SVD para $\mathbf{L}=\mathbf{I}$ y mínimos cuadrados aumentados para $\mathbf{L}=\mathbf{D}_1$), `select_lambda_lcurve` (curvatura de Menger en escala log-log) y `select_lambda_morozov` (método de Brent).
- **`src/run_experiments.py`**: Ejecuta el estudio de condicionamiento, el barrido en $h$, el análisis de Picard, las reconstrucciones sobre $m_1(x) = \sin(2\pi x) + 0.5\cos(4\pi x)$ y $m_2(x) = e^{-60(x-0.35)^2} + 0.6\,\mathbf{1}_{[0.6, 0.85]}(x)$, y la curva de sensibilidad al ruido.
- **`tests/test_inverse_integral.py`**: Verifica algebraica y numéricamente $\det(\mathbf{G}) = h^N$, $\mathbf{G}\mathbf{G}^{-1}=\mathbf{I}$, la equivalencia de los métodos directos sin ruido, el escalamiento lineal de $\kappa_2(\mathbf{G})$ y la superioridad de TSVD/Tikhonov bajo ruido.

---

## 3. Guía y orden recomendado de lectura

Para comprender el proyecto de principio a fin (contexto, fundamentación teórica, implementación y resultados), se sugiere seguir este orden:

1. **Contexto inicial:**
   - Leer `Propuesta_Proyecto_Numérico.pdf` para conocer el planteamiento original y las preguntas centrales.
   - Revisar `AsesoriaCarlos.txt` para entender las decisiones metodológicas (enfoque en álgebra lineal finita, demostración de $\det(\mathbf{G}) = h^N$, cotas de error de diferenciación/cuadratura y distinción entre $\mathbf{L}$ de $\mathbf{PA}=\mathbf{LU}$ y $\mathbf{L}$ de Tikhonov).
2. **Informe completo (resultado principal):**
   - Leer `informe/Informe_Proyecto_Numerico.pdf` (10 páginas). Presenta de forma autocontenida la introducción, las demostraciones teóricas, los métodos de regularización, todas las gráficas generadas y la tabla comparativa final.
3. **Exploración interactiva:**
   - Abrir `proyecto_problemas_inversos.ipynb` para ejecutar paso a paso los experimentos en Python y visualizar los resultados directamente.
4. **Código fuente y reproducibilidad:**
   - Inspeccionar `src/inverse_integral.py` para revisar los detalles algorítmicos y `src/run_experiments.py` para ver cómo se generan las figuras y `results/summary.json`.
   - Ejecutar las pruebas en `tests/test_inverse_integral.py` para validar cada propiedad matemática.
5. **Material complementario del grupo de investigación:**
   - Consultar `Introducci´on a problemas inversos.pdf`, `Introduccion_a_problemas_inversos.ipynb` y `Deconvolucion.jl` para profundizar en ecuaciones de Fredholm, análisis funcional en espacios de Hilbert y deconvolución de imágenes.

---

## 4. Trabajo realizado y logros alcanzados

### Trabajo realizado
- Se demostró analíticamente que $\det(\mathbf{G}) = h^N \neq 0$ y que $\mathbf{G}^{-1}$ coincide con el operador de diferencias finitas hacia atrás, estableciendo la cota de error $\mathcal{O}(h) + \mathcal{O}(\epsilon/h)$.
- Se implementó una biblioteca limpia en Python (`src/inverse_integral.py`) junto con una suite de 4 pruebas unitarias (`tests/test_inverse_integral.py`, todas aprobadas).
- Se generaron datos sintéticos sin *crimen inverso* y se ejecutaron experimentos sistemáticos variando el tamaño de malla $N \in [10, 500]$ y el nivel de ruido $\sigma_\eta \in [10^{-4}, 10^{-2}]$.
- Se redactó y compiló el informe formal en LaTeX (`informe/Informe_Proyecto_Numerico.pdf`) y el cuaderno Jupyter (`proyecto_problemas_inversos.ipynb`).

### Logros cuantitativos principales
- **Confirmación de $\kappa_2(\mathbf{G}) \sim \mathcal{O}(1/h)$:** Para $N \in \{16, 32, 64, 128, 256, 512\}$, el número de condición creció linealmente: $20.92,\; 41.34,\; 82.10,\; 163.60,\; 326.58,\; 652.53$.
- **Demostración del fallo de la inversión directa:** Con $\sigma_\eta = 5\times 10^{-3}$, al refinar la malla el error relativo $L_2$ de la inversión directa crece de $25.59\%$ ($N=20$) a $66.43\%$ ($N=100$) y $406.51\%$ ($N=500$).
- **Recuperación estable mediante regularización ($N=100$, $\sigma_\eta = 5\times 10^{-3}$, $\delta = 0.0387$):**

| Método | Parámetro | Error rel. $L_2$ ($m_1$) | Error RMS ($m_1$) | Error rel. $L_2$ ($m_2$) |
| :--- | :---: | :---: | :---: | :---: |
| Inversión directa ($\mathbf{PA}=\mathbf{LU}$) | — | 66.43% | 0.5252 | 122.13% |
| TSVD (Morozov) | $k^* = 12$ ($m_1$), $6$ ($m_2$) | 10.09% | 0.0798 | 20.84% |
| Tikhonov $\mathbf{L}=\mathbf{I}$ (Curva en L) | $\lambda^* = 1.16\times 10^{-2}$ | 18.39% | 0.1454 | 26.93% |
| Tikhonov $\mathbf{L}=\mathbf{I}$ (Morozov) | $\lambda^* = 2.13\times 10^{-2}$ | 11.49% | 0.0909 | 19.39% |
| **Tikhonov $\mathbf{L}=\mathbf{D}_1$ (Curva en L)** | $\lambda^* = 5.58\times 10^{-4}$ | **7.07%** | **0.0559** | **18.80%** |
| Tikhonov $\mathbf{L}=\mathbf{D}_1$ (Morozov) | $\lambda^* = 1.22\times 10^{-3}$ | 9.96% | 0.0787 | 19.57% |

---

## 5. Cómo reproducir el proyecto

Requisitos: Python 3.11+ con `numpy`, `scipy` y `matplotlib`.

```powershell
# 1. Ejecutar pruebas unitarias
python -m unittest discover -s tests -v

# 2. Reproducir experimentos, figuras y results/summary.json
python src/run_experiments.py

# 3. Regenerar el cuaderno Jupyter (opcional)
python src/build_notebook.py
```
