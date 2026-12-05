# RF-DETR Small на смешанном наборе

Кандидат использовал официальный чекпойнт RF-DETR Small COCO с SHA-256 `d81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33`. Дообучили на тех же 364 внешних кадрах, с замороженным энкодером и новой головой на четыре класса. Вход 512 px, пять эпох, batch 4, LR 0,00015, EMA, seed 20261205, Apple MPS. У сравниваемого Nano вход 384 px, три эпохи и другое начальное состояние. Опыт сравнивает целые конфигурации с разными весами и режимами обучения. Отличие только архитектуры по нему установить нельзя. [Данные, проверка и команды для Nano](universal-rehearsal.md)

Обе части смешанного набора собраны из внешних источников. Финальные фотографии организаторов не использовались. Порог Small выбрали на 80 внешних проверочных кадрах с ручной разметкой и затем применили без изменений к стресс-копиям и 163 внешним проверочным кадрам.

## Результаты

| Набор | Nano ordinary, пороги по классам | Nano смесь, пороги по классам | Small смесь, пороги по классам |
|---|---:|---:|---:|
| Проверка с ручной разметкой, 80 | 1,138 / 76,11% | 1,025 / 78,92% | **0,875 / 82,66%** |
| Те же 80, слабый свет | 1,213 / 74,04% | 1,175 / 75,69% | **1,063 / 79,77%** |
| Те же 80, смаз и шум | 1,238 / 71,65% | 1,063 / 77,12% | **0,925 / 78,86%** |
| Внешняя проверка, 163 | **0,380 / 80,45%** | 0,442 / 78,04% | 0,417 / 78,23% |

В ячейках MAE подсчёта и Macro F1. Поклассовые пороги Small в порядке яблоко, банан, груша, апельсин составили 0,35 / 0,40 / 0,525 / 0,35. При общем пороге 0,35 у Small получилось 0,411 MAE и 79,64% Macro F1 на 163 кадрах. mAP50–95 окончательных рамок при этом пороге составил 0,622 у Small и 0,613 у Nano ordinary на тех же 163.

При поклассовых порогах Small разделил с Nano ordinary результат MAE 0,443 на 88 кадрах из объединённых Open Images и Objects365. На 75 кадрах из Fruit Hackathon v6 Small получил 0,387 против 0,307. Small дал лучший результат на 80 проверочных кадрах с ручной разметкой и обоих искажённых профилях. Для общего счёта на публичных 163 лучше оказался Nano ordinary с порогами по классам. В ходе CPU-оценки исходных 163 кадров медианное время прохода составило примерно 0,19 с для Small и 0,10 с для Nano ordinary. Это замеры отдельных запусков на том же Mac, без оценки холодного старта.

Все пять эпох завершились. Лучший тренерский EMA mAP50–95 на валидации 0,6559, итоговый SHA-256 `3b0668ac638008a1fe114433e288a59ba4a74cc5f6e244bb278e6f40ae8ea6ca`. Локальные веса в `runs/universal-small/small/checkpoint_best_total.pth`. [Сравнение и разрез по источникам](universal-candidates.json) · [Пороги Small](universal-class-thresholds-small.json) · [Хеш и настройки](universal-training/small/checkpoint.json) · [Журнал обучения](universal-training/small/training.log) · [Метрики по эпохам](universal-training/small/metrics.csv)

## Повтор запуска

Из корня проекта, где подготовлен `runs/universal-rehearsal/dataset`. Источник стартовых весов и контрольная сумма зафиксированы в коде. [Чекпойнт производителя](https://repo.roboflow.com/rfdetr/small_coco/checkpoint_best_regular.pth)

```bash
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
root=runs/universal-small-reproduce
data=runs/universal-rehearsal/dataset
weights=.fruitlab/pretrained/v6
public=../.fruitlab/benchmarks/common-heldout-candidate
checkpoint="$root/small/checkpoint_best_total.pth"

.venv/bin/python -m benchmarks.train_universal_small --initial "$weights/rf-detr-small-coco.pth" \
  --dataset "$data" --output "$root/small" --device mps --epochs 5 --batch-size 4
.venv/bin/python -m benchmarks.evaluate_manual_experiment --weights "$weights" \
  --checkpoint "$checkpoint" --val-coco-directory "$data/valid" --output "$root/small-evaluation"
.venv/bin/python -m benchmarks.evaluate_manual_experiment --weights "$weights" \
  --checkpoint "$checkpoint" --public-dataset "$public" --profile clean --output "$root/small-public"
.venv/bin/python -m benchmarks.select_manual_threshold \
  --runs "$root" --variants small --output "$root/threshold-selection.json"
.venv/bin/python -m benchmarks.calibrate_fruit_class_thresholds \
  --validation "$root/small-evaluation/predictions.json" \
  --public "$root/small-public/predictions.json" --baseline 0.35 \
  --output "$root/class-thresholds.json"
```
