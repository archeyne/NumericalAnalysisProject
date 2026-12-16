# Problema inverso lineal: recuperación de una función a partir de su integral

Proyecto final del curso de **Análisis Numérico** (Universidad Nacional de Colombia — Sede Bogotá).

> **Resultado principal:** El informe final completo del proyecto se encuentra en [`informe/Informe_Proyecto_Numerico.pdf`](informe/Informe_Proyecto_Numerico.pdf) (13 páginas), donde se presentan el marco teórico, las demostraciones algebraicas y numéricas, las figuras experimentales, la extensión a deconvolución de imágenes 2D y el análisis comparativo de resultados.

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
├── README.md                                 # Portada: resumen, mapa del repo y enlace al informe
├── requirements.txt                          # Dependencias de Python (numpy, scipy, matplotlib)
├── .gitignore                                # Exclusión de temporales (__pycache__, *.aux, *.log)
│
├── informe/                                  # [ENTREGABLE PRINCIPAL]
│   ├── Informe_Proyecto_Numerico.tex         # Fuente LaTeX del informe final
│   └── Informe_Proyecto_Numerico.pdf         # Informe final compilado (13 páginas; resultado principal)
│
├── notebooks/                                # [ENTREGABLE INTERACTIVO PROPIO]
│   └── proyecto_problemas_inversos.ipynb     # Cuaderno Jupyter interactivo (teoría + código + gráficas)
│
├── src/                                      # [CÓDIGO PROPIO]
│   ├── inverse_integral.py                   # Módulo 1D: matrices, solvers directos, TSVD y Tikhonov
│   ├── run_experiments.py                    # Script que ejecuta los experimentos 1D y genera figuras/métricas
│   ├── deconvolution_2d.py                   # Módulo 2D: kernels separables, Kronecker SVD, Tikhonov y TSVD
│   ├── run_deconvolution_experiments.py      # Script que ejecuta los 2 casos 2D y genera figuras/métricas
│   └── build_notebook.py                     # Script generador del cuaderno en notebooks/
│
├── tests/                                    # [VERIFICACIÓN PROPIA]
│   ├── test_inverse_integral.py              # Pruebas unitarias y de verificación numérica 1D
│   └── test_deconvolution_2d.py              # Pruebas unitarias de deconvolución 2D y Kronecker SVD
│
├── figures/                                  # [SALIDAS GENERADAS]
│   ├── fig1_condicionamiento_espectro.png    # Crecimiento de kappa_2(G) ~ O(1/h) y espectro singular
│   ├── fig2_inversion_directa_fallo.png      # Fallo de inversión directa y competencia O(h) vs O(eps/h)
│   ├── fig3_picard_y_filtros.png             # Condición discreta de Picard y factores de filtro
│   ├── fig4_tsvd_y_tikhonov_m1.png           # Reconstrucciones de m1(x) y error puntual absoluto
│   ├── fig5_curva_L_y_morozov.png            # Curva en L (codo) y principio de discrepancia de Morozov
│   ├── fig6_comparacion_m2_y_sensibilidad.png# Reconstrucción de m2(x) y sensibilidad al nivel de ruido
│   ├── fig7_deconv_espectro_kronecker.png    # Espectros 1D y orden no monótono de Sigma_v kron Sigma_u
│   ├── fig8_deconv_caso1_movimiento.png      # Caso 1 2D: fantoma geométrico + movimiento horizontal
│   └── fig9_deconv_caso2_gaussiano.png       # Caso 2 2D: textura suave + desenfoque gaussiano 2D
│
├── results/                                  # [MÉTRICAS REPRODUCIBLES]
│   ├── summary.json                          # Resultados cuantitativos completos de los experimentos 1D
│   └── deconvolution_summary.json            # Resultados cuantitativos de los experimentos 2D
│
├── sources/                                  # [DOCUMENTOS FUENTE / INSUMOS DE ORIGEN]
│   ├── Propuesta_Proyecto_Numérico.pdf       # Propuesta preliminar aprobada del proyecto
│   └── AsesoriaCarlos.txt                    # Notas de asesoría que guiaron el diseño metodológico
│
└── references/                               # [REFERENCIAS EXTERNAS / GRUPO DE INVESTIGACIÓN]
    ├── Introduccion_a_problemas_inversos.pdf # Apuntes base sobre problemas inversos
    ├── Introduccion_a_problemas_inversos.ipynb
    └── Deconvolucion.jl                      # Notebook de referencia para deconvolución 2D en Julia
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

1. **Contexto inicial (`sources/`):**
   - Leer `sources/Propuesta_Proyecto_Numérico.pdf` para conocer el planteamiento original y las preguntas centrales.
   - Revisar `sources/AsesoriaCarlos.txt` para entender las decisiones metodológicas (enfoque en álgebra lineal finita, demostración de $\det(\mathbf{G}) = h^N$, cotas de error de diferenciación/cuadratura y distinción entre $\mathbf{L}$ de $\mathbf{PA}=\mathbf{LU}$ y $\mathbf{L}$ de Tikhonov).
2. **Informe completo (resultado principal):**
   - Leer `informe/Informe_Proyecto_Numerico.pdf` (13 páginas). Presenta de forma autocontenida la introducción, las demostraciones teóricas 1D, los métodos de regularización, la aplicación práctica en deconvolución 2D, todas las gráficas generadas y las tablas comparativas.
3. **Exploración interactiva (`notebooks/`):**
   - Abrir `notebooks/proyecto_problemas_inversos.ipynb` para ejecutar paso a paso los experimentos en Python y visualizar los resultados directamente.
4. **Código fuente y reproducibilidad (`src/` y `tests/`):**
   - Inspeccionar `src/inverse_integral.py` y `src/deconvolution_2d.py` para revisar los detalles algorítmicos, y `src/run_experiments.py` / `src/run_deconvolution_experiments.py` para ver cómo se generan las figuras y métricas.
   - Ejecutar las pruebas en `tests/` para validar cada propiedad matemática.
5. **Material de referencia (`references/`):**
   - Consultar `references/Introduccion_a_problemas_inversos.pdf`, `references/Introduccion_a_problemas_inversos.ipynb` y `references/Deconvolucion.jl` para profundizar en ecuaciones de Fredholm, análisis funcional en espacios de Hilbert y deconvolución de imágenes.

---

## 4. Trabajo realizado y logros alcanzados

### Trabajo realizado
- Se demostró analíticamente que $\det(\mathbf{G}) = h^N \neq 0$ y que $\mathbf{G}^{-1}$ coincide con el operador de diferencias finitas hacia atrás, estableciendo la cota de error $\mathcal{O}(h) + \mathcal{O}(\epsilon/h)$.
- Se implementó una biblioteca limpia en Python (`src/inverse_integral.py` para 1D y `src/deconvolution_2d.py` para 2D) junto con una suite de 8 pruebas unitarias (`tests/test_inverse_integral.py` y `tests/test_deconvolution_2d.py`, todas aprobadas).
- Se generaron datos sintéticos sin *crimen inverso* y se ejecutaron experimentos sistemáticos variando el tamaño de malla $N \in [10, 500]$ y el nivel de ruido $\sigma_\eta \in [10^{-4}, 10^{-2}]$.
- Se redactó y compiló el informe formal en LaTeX (`informe/Informe_Proyecto_Numerico.pdf`) y el cuaderno Jupyter (`notebooks/proyecto_problemas_inversos.ipynb`).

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

- **Extensión a deconvolución 2D ($n=128$, $\sigma_\theta = 0.02$, sin crimen inverso):**
  - **Caso 1 (Fantoma geométrico + movimiento horizontal):** La inversión directa diverge ($297.54\%$), mientras Tikhonov ($\lambda^* = 1.66\times 10^{-1}$) logra **$16.92\%$** y TSVD ($p_u=128, p_v=21$) logra **$20.55\%$**.
  - **Caso 2 (Textura suave + desenfoque gaussiano 2D):** La inversión directa explota ($4.06\times 10^5$ en error relativo), mientras Tikhonov ($\lambda^* = 1.77\times 10^{-1}$) logra **$6.50\%$** y TSVD ($p_u=6, p_v=6$) logra **$1.56\%$**.

---

## 5. Cómo reproducir el proyecto

Requisitos: Python 3.11+ con `numpy`, `scipy` y `matplotlib`.

```powershell
# 1. Ejecutar pruebas unitarias
python -m unittest discover -s tests -v

# 2. Reproducir experimentos, figuras y resultados JSON (1D y 2D)
python src/run_experiments.py
python src/run_deconvolution_experiments.py

# 3. Regenerar el cuaderno Jupyter (opcional)
python src/build_notebook.py
```

---

## 6. Agradecimientos y créditos

Agradecimientos especiales a los autores del trabajo **«Introducción a problemas inversos»** (`references/`), sobre el cual se fundamenta este proyecto —que, a grandes rasgos, constituye una revisión y estudio aplicado de su desarrollo—:

- **Cristian Camilo Barreto Bejarano** (`cbarreto@unal.edu.co`)
- **Juan Diego Murcia Porras** (`jmurciap@unal.edu.co`)
- **Carlos Enrique Nosa Guzmán** (`cnosa@unal.edu.co`)
- **Douglas Leonardo Velásquez Rodríguez** (`dovelasquezr@unal.edu.co`)

Un agradecimiento especial a **Carlos Enrique Nosa Guzmán** por su asesoría, orientación y acompañamiento durante la realización de este proyecto.
