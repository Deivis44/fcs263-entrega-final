# Predicción de la adopción tecnológica con una NN y una PINN

Proyecto final de Fundamentos de Ciencias de Sistemas (FCS-263). El experimento compara una red neuronal convencional y dos variantes de una red informada por la física (PINN) en un modelo de adopción y sustitución de tecnologías.

## Ejecutar

Se verificó con Python 3.12.13 y PyTorch 2.9.1 para CPU. Los comandos siguientes se ejecutan en la raíz del repositorio con Python 3.12:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.9.1+cpu'
python -m pip install -r requirements.txt
python experimento.py
```

En Windows PowerShell, activa el entorno con `.\.venv\Scripts\Activate.ps1`. Si tienes un sistema con `uv`, puedes preparar el mismo entorno sin activar la carpeta:

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index https://download.pytorch.org/whl/cpu 'torch==2.9.1+cpu'
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python experimento.py
```

El programa usa la semilla 263 y genera en `resultados/` las figuras y los CSV de datos, calibración, errores y tiempos. Los errores se guardan como fracciones en los CSV y se muestran como porcentajes en la terminal. Los tiempos de entrenamiento dependen del equipo.

## Resultado esperado

Con 20 observaciones, el error normalizado en extrapolación para la cuota tradicional es **14,04 %** con la NN y **0,13 %** con la PINN global. En el horizonte de doce años, el error de la cuota nueva es **6,71 %** para la PINN local y **0,10 %** para la PINN global.
