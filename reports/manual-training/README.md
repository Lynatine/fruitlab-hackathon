# Дообучение RF-DETR на внешней выборке с ручной разметкой

Оба прогона стартовали с проверенных весов RF-DETR v6. Обучили голову и остальные незамороженные слои на Apple GPU. В каждом прогоне было 3 эпохи, batch 8, вход 384 px, learning rate 0,00005, seed 20261205, замороженный энкодер DINOv2 и EMA. Итоговый чекпойнт выбран библиотекой по EMA mAP50–95 на общей части `val`. Этот набор участвовал в выборе эпохи. Отдельно проверили те же веса на публичном наборе из 163 фото.

## Данные и происхождение

В `ordinary.zip` было 197 обучающих и 80 проверочных кадров. Удалили из `train` две побайтные копии бананов и два уменьшенных фото, совпадающих с Open Images из публичной проверки. Осталось 193 кадра для обучения и 80 для проверки. `ordinary` и `augmented_mild` имеют одинаковую разметку и побайтно одинаковые `val`. В подготовленном `augmented_mild` 57 изменённых изображений из 193 (30 смазанных, 14 затемнённых, 13 с шумом). `fruits_yolo_csv.zip` проверили отдельно. В нём на 11 обучающих смешанных фото меньше и другая разметка кадра `mixed_005.jpg` в валидации. Для парного сравнения использован более поздний разрез.

Шесть кадров в манифесте явно отмечены как Wikimedia. Ещё один кадр из папки `fruits/fake` повторяет известное фото грейпфрута с Wikimedia с другим разрешением. Обе копии остались в обучающем экспериментальном наборе. В `val` их нет. Фотографии из этой выборки найдены в интернете и размечены вручную. Все кадры этой проверки внешние. Этот опыт не является обучением и оценкой на собственной съёмке. [Аудит архивов](../manual-data-audit.json) · [Сверка с публичными данными](../manual-provenance-crosscheck.json)

## Протокол проверки

Все кандидаты и исходный v6 прошли одинаковую обработку на CPU с порогом 0,35, NMS 0,70, условной проверкой маской руки и CLIP ViT-B/32 с зазором 0,03. Для совпадения рамок использовался IoU 0,50. mAP в этих таблицах относится к окончательным рамкам после рабочего порога и фильтров. Скопированные метрики тренера рассчитаны отдельно.

Синтетические проверки изменяют только пиксели тех же 80 кадров. При слабом свете используется гамма 1,65 и множитель яркости 0,80. При смазе используется ядро 5 px и нормальный шум с σ = 8 на шкале 0–255. Угол и шум воспроизводятся от имени кадра и зерна 20261205. Это стресс-копии общей валидации. Публичный набор проверялся без этих изменений.

## Результаты

| Набор | Детектор + CLIP | MAE подсчёта ↓ | Macro F1 ↑ | mAP50 | mAP50–95 | Точный общий счёт |
|---|---|---:|---:|---:|---:|---:|
| Проверочные 80, обычные фото | Исходный v6 | 1,350 | 69,11% | 0,574 | 0,412 | 45/80 |
| | v6 после `ordinary` | 1,325 | 73,63% | 0,702 | 0,526 | 42/80 |
| | v6 после `augmented_mild` | 1,288 | 73,92% | 0,705 | 0,528 | 43/80 |
| Проверочные 80, слабый свет | Исходный v6 | 1,425 | 65,95% | 0,539 | 0,390 | 44/80 |
| | v6 после `ordinary` | 1,300 | 72,69% | 0,688 | 0,512 | 44/80 |
| | v6 после `augmented_mild` | 1,263 | 72,01% | 0,678 | 0,507 | 47/80 |
| Проверочные 80, смаз и шум | Исходный v6 | 1,400 | 63,77% | 0,515 | 0,369 | 43/80 |
| | v6 после `ordinary` | 1,363 | 70,01% | 0,663 | 0,503 | 45/80 |
| | v6 после `augmented_mild` | 1,400 | 70,05% | 0,658 | 0,495 | 45/80 |
| Публичные 163 | Исходный v6 | 0,393 | 76,11% | 0,717 | 0,567 | 130/163 |
| | v6 после `ordinary` | 0,497 | 77,52% | 0,779 | 0,613 | 126/163 |
| | v6 после `augmented_mild` | 0,509 | 75,96% | 0,767 | 0,610 | 125/163 |

При одинаковом пороге адаптация на `augmented_mild` дала минимальный MAE на обычной и тёмной версиях проверочного набора. На версиях со смазом и шумом минимальный MAE у `ordinary`. На публичном наборе исходный v6 с CLIP дал самый точный счёт. Обе адаптации нашли больше груш на публичных кадрах (31 против 22), но ложных рамок груш стало 27 и 30 соответственно вместо 6. Обе адаптации завершены и сохранены для повторения опыта. Дополнительный подбор рабочего порога для приложения записан отдельно. [Подбор порога](../manual-threshold-selection.json)

[Исходный v6, 80 фото](v6-evaluation.json) · [Исходный v6, 163 фото](v6-public.json) · [Ordinary, проверка 80](ordinary/evaluation.json) · [Ordinary, проверка 163](ordinary/public.json) · [Mild, проверка 80](augmented_mild/evaluation.json) · [Mild, проверка 163](augmented_mild/public.json)

Для каждой адаптации в отчётах сохранены хеш итоговых весов, параметры тренера, эпохи и журнал. Полные локальные веса находятся в `runs/manual-comparison/ordinary/checkpoint_best_total.pth` и `runs/manual-comparison/augmented_mild/checkpoint_best_total.pth`.

## Воспроизведение

Запускайте из корня FruitLab-Submission на машине с Python 3.12 и установленными `requirements-web.txt`, `rfdetr[train]==1.13.0`, `opencv-python==5.1.0.95` и PyYAML. Для Apple GPU нужен PyTorch с MPS. На CPU поддерживается `--device cpu`, результат и время могут отличаться.

```bash
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
public=../.fruitlab/benchmarks/common-heldout-candidate
root=runs/manual-reproduce
weights=.fruitlab/pretrained/v6

.venv/bin/python -m benchmarks.prepare_manual_experiment \
  --ordinary "$HOME/Downloads/ordinary.zip" \
  --mild "$HOME/Downloads/augmented_mild.zip" \
  --csv "$HOME/Downloads/fruits_yolo_csv.zip" \
  --public-images "$public/images" \
  --output "$root/datasets" --report "$root/data-audit.json"

.venv/bin/python -m benchmarks.evaluate_manual_experiment --weights "$weights" \
  --val-coco-directory "$root/datasets/ordinary/valid" --output "$root/v6-evaluation"
.venv/bin/python -m benchmarks.evaluate_manual_experiment --weights "$weights" \
  --public-dataset "$public" --profile clean --output "$root/v6-public"

for candidate in ordinary augmented_mild; do
  .venv/bin/python -m benchmarks.train_manual_rfdetr --weights "$weights" \
    --dataset "$root/datasets/$candidate" --output "$root/$candidate" \
    --epochs 3 --batch-size 8 --device mps
  checkpoint="$root/$candidate/checkpoint_best_total.pth"
  .venv/bin/python -m benchmarks.evaluate_manual_experiment --weights "$weights" \
    --checkpoint "$checkpoint" --val-coco-directory "$root/datasets/ordinary/valid" \
    --output "$root/$candidate-evaluation"
  .venv/bin/python -m benchmarks.evaluate_manual_experiment --weights "$weights" \
    --checkpoint "$checkpoint" --public-dataset "$public" --profile clean \
    --output "$root/$candidate-public"
done
```

Для повторения проверки пересечений нужна та же локальная копия публичного набора `common-heldout-candidate` из предыдущего прогона, включая разметку. [Подготовка публичного набора](../../benchmarks/prepare_common_fruit_test.py)
