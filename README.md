# FEM Laplace Eigenvalue Project

Проект решает задачу собственных чисел для оператора Лапласа:

```text
-Δu = λu в Ω,
u = 0 на ∂Ω.
```

Численная схема: треугольные P1 конечные элементы, регулярная квадратно-треугольная сетка на охватывающем прямоугольнике, фильтрация треугольников по функции принадлежности области, обобщённая задача `K U = λ M U`.

## Как запустить

```bash
pip install -r requirements.txt
python main.py
```

В Spyder откройте `main.py`, поставьте рабочую папку на корень проекта и нажмите Run.

## Где менять параметры

Все основные параметры находятся в `config.py`:

- `nx`, `ny` — число разбиений по осям;
- `domain_name` — `circle`, `ellipse`, `wavy`, `star`;
- `num_eigs` — число собственных пар;
- `convergence_grid_sizes` — сетки для исследования сходимости;
- `show_figures` — показывать ли графики;
- `save_figures` — сохранять ли графики в `results/`.

## Структура

```text
main.py
config.py
geometry/
mesh/
fem/
solver/
postprocessing/
tests/
results/
```

## Результаты

После запуска появляются:

- первые собственные значения в консоли;
- `results/mesh.png`;
- `results/mode_1.png`;
- `results/mode_2.png`;
- `results/convergence.csv`.

## Мини-тесты

```bash
pytest
```
