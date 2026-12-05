# Смешанное дообучение RF-DETR

## Цель и данные

Гипотеза состоит в том, что возврат к части первоначальных примеров v6 при дообучении сохранит качество на сценах из разных источников. В смесь вошли 192 кадра из очищенной внешней выборки `ordinary` с ручной разметкой и 172 кадра из первоначальной обучающей части Fruit Hackathon v6. Из 364 обучающих кадров 66 фоновые. Снимки из `ordinary` найдены в интернете и размечены вручную. В этой смеси **0 фото собственной съёмки участников**. Эксперимент сравнивает варианты работы с публичными данными и сам по себе не закрывает правило хакатона о собственной съёмке и обучении на ней.

Из обучающей части `ordinary` ранее убрали два побайтных дубля и две копии фотографий Open Images. Перед смешиванием дополнительно убрали фоновое фото `background_013.jpg`, уменьшенную копию Wikimedia. Оставили атрибутированный оригинал `background_029.jpg`. В объединённом наборе проверили точные совпадения и pHash с расстоянием до 6, включая зеркальные копии, внутри обучения и против 80 проверочных кадров с ручной разметкой, публичных 163 и доступных для декодирования кадров из `valid/test` Fruit Hackathon v6. Один анимированный файл Fruit Hackathon v6 из `valid` пропущен при дополнительной проверке пересечений и не использован в обучении. Проверочная часть с ручной разметкой сохранена побайтно. Протокол не использует финальный набор организаторов. [Аудит данных и хеши](universal-data-audit.json)

Источники Fruit Hackathon v6 приведены в `SOURCES.txt` исходного архива. [Fruit Images for Object Detection](https://www.kaggle.com/datasets/mbkinaci/fruit-images-for-object-detection) · [Pear640](https://doi.org/10.17770/etr2023vol1.7293) · [Open Images](https://storage.googleapis.com/openimages/web/download_v7.html)

## Настройки

Начальные веса совпадают с исходным v6, энкодер заморожен. Три эпохи на MPS, batch 8, LR 0,00005, вход 384 px, seed 20261205, EMA. NMS 0,70, CLIP ViT‑B/32 с зазором 0,03 и маска руки одинаковы для сравниваемых моделей. Сначала сравнивается рабочий confidence 0,35, затем для каждого кандидата используется фиксированный дополнительный порог, выбранный по Macro F1 на чистых 80 проверочных кадрах с ручной разметкой. Публичные 163 не участвуют в выборе порога. Сравнение смотрит на чистые кадры и стресс-копии с гаммой, затемнением, смазом и шумом по прежнему протоколу.

## Результаты RF-DETR Nano

Обе модели сравниваются попарно на одних и тех же фотографиях. В таблице каждая ячейка содержит MAE подсчёта и Macro F1.

| Набор | Ordinary, порог 0,35 | Смесь, порог 0,35 | Ordinary, пороги по классам | Смесь, пороги по классам |
|---|---:|---:|---:|---:|
| Проверка с ручной разметкой, 80 | 1,325 / 73,63% | 1,125 / 75,84% | 1,138 / 76,11% | **1,025 / 78,92%** |
| Те же 80, слабый свет | 1,300 / 72,69% | 1,150 / 75,55% | 1,213 / 74,04% | **1,175 / 75,69%** |
| Те же 80, смаз и шум | 1,363 / 70,01% | 1,225 / 74,55% | 1,238 / 71,65% | **1,063 / 77,12%** |
| Внешняя проверка, 163 | 0,497 / 77,52% | 0,521 / 75,98% | **0,380 / 80,45%** | 0,442 / 78,04% |

После подбора одного порога на каждый вариант обычный `ordinary` получил 0,425, смесь 0,450. На 163 фото получилось 0,436 против 0,423 MAE. Интервал парного бутстрэпа разницы смеси и `ordinary` от −0,074 до +0,055, поэтому улучшение от смеси по этому сравнению неустойчиво. При одинаковой процедуре выбора отдельных порогов по классам `ordinary` лучше посчитал плоды на внешних 163 фото, а смесь сохранила преимущество на проверочных кадрах с ручной разметкой и их стресс-копиях. Стресс-копии повторно используют те же 80 сюжетов.

RF-DETR Nano из смеси сохранён как проверенный исследовательский кандидат. SHA-256 `7d2942a8c5f6e8fe9d4cc2c2ddfc1c21a122b53a4dfdee53abe2d1f7adb53032`. [Параметры и хеш](universal-training/checkpoint.json) · [Журнал обучения](universal-training/training.log) · [Метрики по эпохам](universal-training/metrics.csv) · [Попарное сравнение](universal-comparison.json) · [Пороги смеси по классам](universal-class-thresholds-rehearsal.json)

## Повтор запуска

Для подбора и оценки используются уже подготовленные `ordinary` и публичный набор из предыдущего опыта. [Подготовка ordinary](manual-training/README.md)

```bash
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
root=runs/universal-reproduce
weights=.fruitlab/pretrained/v6
public=../.fruitlab/benchmarks/common-heldout-candidate
source="$root/fruit_clean_v1.zip"
mkdir -p "$root"
unzip -p "$HOME/Downloads/Fruit-Hackathon-v6.zip" Fruit-Hackathon-v6/data/fruit_clean_v1.zip > "$source"

.venv/bin/python -m benchmarks.prepare_universal_experiment \
  --manual runs/manual-comparison/datasets/ordinary --v6 "$source" \
  --public-images "$public/images" --output "$root/dataset" --report "$root/data-audit.json"
.venv/bin/python -m benchmarks.train_manual_rfdetr --weights "$weights" \
  --dataset "$root/dataset" --output "$root/rehearsal" --device mps --epochs 3 --batch-size 8
checkpoint="$root/rehearsal/checkpoint_best_total.pth"
.venv/bin/python -m benchmarks.evaluate_manual_experiment --weights "$weights" \
  --checkpoint "$checkpoint" --val-coco-directory "$root/dataset/valid" --output "$root/rehearsal-evaluation"
.venv/bin/python -m benchmarks.evaluate_manual_experiment --weights "$weights" \
  --checkpoint "$checkpoint" --public-dataset "$public" --profile clean --output "$root/rehearsal-public"
.venv/bin/python -m benchmarks.select_manual_threshold \
  --runs "$root" --variants rehearsal --output "$root/threshold-selection.json"
.venv/bin/python -m benchmarks.calibrate_fruit_class_thresholds \
  --validation "$root/rehearsal-evaluation/predictions.json" \
  --public "$root/rehearsal-public/predictions.json" --baseline 0.45 \
  --output "$root/class-thresholds.json"
.venv/bin/python -m benchmarks.compare_universal_experiment --ordinary-runs runs/manual-comparison \
  --rehearsal-runs "$root" --ordinary-thresholds reports/manual-threshold-selection.json \
  --rehearsal-thresholds "$root/threshold-selection.json" --output "$root/comparison.json"
```
