# Метрики, валидация и бейзлайн

29 ноября 2026 · Проект «Занятость зарядных станций» · Чекпоинт 2

**Результат.** Бейзлайн по типу места и часу подключения показал в среднем **ROC-AUC 0,6775** и **Brier score 0,2202** на июльском и августовском сплитах. У прогноза по общей частоте класса метрики составили 0,5000 и 0,2427. Сентябрь 2022 оставлен для финальной оценки.

## Задача и метрики

В момент подключения к медленной зарядке оцениваем вероятность того, что автомобиль останется подключённым строго дольше 120 минут. Объект — одна сессия. Таргет равен 1 при `end - start > 7200` секунд. Ровно два часа дают класс 0. Постановка и правила очистки описаны в [описании проекта](../../../README.md).

- **ROC-AUC — основная метрика выбора модели.** Она оценивает, насколько хорошо модель ранжирует длинные сессии выше остальных. Выше лучше.
- **Brier score — дополнительная метрика.** Это среднее значение `(p − y)²` для вероятностей положительного класса. Ниже лучше.

## Временное разбиение

Месяц сессии определяет её локальное время начала. Начало окна включается, правая граница исключается. В обучение входят сессии, начавшиеся и завершившиеся строго раньше границы обучения.

| Этап | Граница обучения | Период оценки по началу сессии | Train | Оценка |
| --- | --- | --- | ---: | ---: |
| Валидация 1 | 1 июля 2022 | Июль | 40 952 | 6 022 |
| Валидация 2 | 1 августа 2022 | Август | 46 998 | 6 108 |
| Финальный тест | 1 сентября 2022 | 1 сентября – 1 октября 2022 | 53 101 | 4 715 |

Для валидации берём сессии, начавшиеся строго раньше, чем за 7 201 секунду до следующего месяца. По этому правилу исключены 11 сессий в июле и 17 в августе. Через 7 201 секунду после старта класс уже можно определить независимо от полной длительности, если события подключения и отключения доступны в момент их наступления. Все модели и варианты обработки сравниваются на одних и тех же строках валидации. Метрики сентября считаются после выбора признаков, обработки аномалий и модели.

## Бейзлайн и результаты

На каждом сплите сравнили два прогноза.

1. **Общая частота** `p₀` — доля длинных сессий в обучающей части текущего сплита.
2. **Сглаженная частота по типу места и часу старта** — `p = (k + 20 × p₀) / (n + 20)`, где `n` — число обучающих сессий для пары `(Location, час)`, а `k` — число длинных сессий в этой паре. Для пары, которой не было в обучении, используется `p₀`. Вес сглаживания 20 выбран заранее и одинаков для обоих сплитов.

| Валидация | ROC-AUC общей частоты | Brier общей частоты | ROC-AUC по типу места и часу | Brier по типу места и часу |
| --- | ---: | ---: | ---: | ---: |
| Июль | 0,5000 | 0,2423 | 0,6783 | 0,2199 |
| Август | 0,5000 | 0,2432 | 0,6767 | 0,2206 |
| Среднее по двум месяцам | 0,5000 | 0,2427 | **0,6775** | **0,2202** |

Тип места и час старта улучшили обе метрики в каждом месяце. Средний Brier score снизился на 0,0225. Сглаженную частоту берём как бейзлайн для сравнения с логистической регрессией и CatBoost. При проверке пользы истории станции в признаки каждой сессии входят только события, завершившиеся до её старта, в том числе завершения из предыдущих периодов.

## Воспроизведение

Расчёт использует оригинальный `ChargingRecords.csv` версии 1. Из 72 856 строк остаются 57 866 сессий после отбора медленных зарядок, удаления точных дублей и исключения неположительных длительностей. [Датасет Figshare](https://figshare.com/articles/dataset/A_dataset_for_multi-faceted_analysis_of_electric_vehicle_charging_transactions/22495141)

Код можно выполнить одной ячейкой в ноутбуке с установленными `pandas` и `scikit-learn`. Для сентября он выводит только число строк.

```python
from hashlib import md5
from io import BytesIO
from urllib.request import urlopen

import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

with urlopen("https://ndownloader.figshare.com/files/39952252", timeout=30) as response:
    raw = response.read()
assert md5(raw).hexdigest() == "09522f5d04d44a18548ac82c2b993663"

sessions = pd.read_csv(BytesIO(raw))
assert len(sessions) == 72_856
sessions = sessions.loc[sessions["ChargerType"].eq(0)].drop_duplicates().copy()
for prefix in ("Start", "End"):
    sessions[prefix] = pd.to_datetime(
        sessions[prefix + "Day"] + " " + sessions[prefix + "Time"],
        format="%Y-%m-%d %H:%M:%S",
    )
duration = (sessions["End"] - sessions["Start"]).dt.total_seconds()
sessions = sessions.loc[duration.gt(0)].copy()
assert len(sessions) == 57_866

test_start = pd.Timestamp("2022-09-01")
test_stop = pd.Timestamp("2022-10-01")
test_n = sessions["Start"].between(test_start, test_stop, inclusive="left").sum()
history = sessions.loc[sessions["Start"].lt(test_start)].copy()
history["y"] = duration.loc[history.index].gt(7200).astype(int)
history["hour"] = history["Start"].dt.hour
history["Location"] = history["Location"].fillna("<missing>")

group_keys = ["Location", "hour"]
weight = 20
buffer = pd.Timedelta(seconds=7201)
scores = []

for first_day, next_month in [("2022-07-01", "2022-08-01"), ("2022-08-01", "2022-09-01")]:
    start, stop = pd.Timestamp(first_day), pd.Timestamp(next_month)
    train = history.loc[history["Start"].lt(start) & history["End"].lt(start)]
    validation = history.loc[history["Start"].ge(start) & history["Start"].lt(stop - buffer)]
    prior = train["y"].mean()
    group = train.groupby(group_keys)["y"].agg(positives="sum", count="size")
    group["p"] = (group["positives"] + weight * prior) / (group["count"] + weight)
    prediction = validation.join(group["p"], on=group_keys)["p"].fillna(prior)
    y = validation["y"]
    constant = [prior] * len(validation)
    scores.append({
        "validation": first_day[:7],
        "train_n": len(train),
        "validation_n": len(validation),
        "constant_auc": roc_auc_score(y, constant),
        "constant_brier": brier_score_loss(y, constant),
        "grouped_auc": roc_auc_score(y, prediction),
        "grouped_brier": brier_score_loss(y, prediction),
    })

results = pd.DataFrame(scores).set_index("validation")
print(results.round(4).to_string())
print(results.loc[:, "constant_auc":].mean().round(4).to_string())
print(f"Final train: {history['End'].lt(test_start).sum()}, September test: {test_n}")
```
