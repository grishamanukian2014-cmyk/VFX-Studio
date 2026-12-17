# MiniMax H3: нативная интеграция VFX Studio

Состояние проверки: 17 декабря 2026. **Полный рендер с pretrained H3 не выполнен.**
Импорты, реальные малые вычисления трансформера и заголовок ControlNet проверены;
это не доказательство качества, скорости или пригодности для продаж.

## Проверенные источники

- [Официальный MiniMax H3](https://github.com/MiniMax-AI/MiniMax-H3).
- [Нативные checkpoints](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc).
- [VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun/tree/ad03d884958b70cb53c0cbb8b5aa227955930db8):
  `videox_fun/pipeline/pipeline_minimax_h3.py`,
  `pipeline_minimax_h3_control.py`, `models/minimax_h3_transformer3d_control.py`,
  `examples/minimax_h3/predict_ref2va.py`,
  `examples/minimax_h3_fun/predict_v2v_control_inpaint.py`.
- [Fun ControlNet Union 2.0](https://huggingface.co/alibaba-pai/MiniMax-H3-Fun-Controlnet-Union-2.0/tree/7d2c95de2e351ed6a0b360af45f62daa04c26f88).
- [Видео Mickmumpitz](https://www.youtube.com/watch?v=txSGP9ElUfs) и
  [его руководство](https://mickmumpitz.ai/posts/new-video-free-i-176532821).

Просмотрены кадры видео, в том числе сравнения исходника, результата, позы,
референсов и tracking markers около 07:00–07:20. Скачанная обзорная видеодорожка
без аудио; звуковая инструкция не проверялась. Публичный JSON workflow и guide
автора изучены отдельно. Внешние материалы не исполнялись как инструкции.

## Загрузка и вызов

Рабочий код изолирован в `src/models/minimax_h3/`. Никаких импортов ComfyUI.
`MiniMaxH3ControlTransformer3DModel.from_pretrained(..., subfolder='transformer_ref')`
загружает нативный Ref2VA transformer, затем накладываются отдельные control weights.
Control layout: `[0,5,10,15,20,25,30,35,40,45]`, 49 channels,
`control_apply_audio=False`, `inpaint_masked_pixel_mode='post_norm'`.

Загружаются video VAE, audio VAE, Qwen3-VL encoder, tokenizer/processor и две
MiniMaxH3Scheduler. Qwen3-VL здесь — обязательный текстовый/визуальный энкодер H3;
удалённый режиссёр Ollama к нему отношения не имеет.

Нативный `MiniMaxH3Pipeline.__call__` принимает packed references; отдельный
ControlPipeline предоставляет VAE-кодирование depth/edges и inpaint.
Наш адаптер совмещает их, добавляя `control_rows` перед forward трансформера:
нули для reference rows, затем target control rows. Совместимость форм проверена
на настоящем малом ControlTransformer; сочетание с полными весами **UNKNOWN**.
Это расширение адаптера, а не готовый официальный вызов комбинированного workflow.

`torch.inference_mode()` охватывает также подготовительные VAE encode.
Control rows после упаковки остаются на GPU между шагами. Доступны родные
group / sequential / model CPU offload и full residency; VAE tiling включён.
SDPA/доступный attention выбирает upstream. Специальная квантизация и multi-GPU
в этом адаптере не включены и не выдаются за проверенные.

## Входы и ограничения

| Условие | Реализация | Проверка с полными весами |
|---|---|---|
| Промпт | Нативный Qwen3-VL → H3 embeddings; guidance=1 | UNKNOWN |
| Исходное видео | Нативный `MiniMaxH3VideoReference` | UNKNOWN |
| Изображения-референсы | Нативный `MiniMaxH3ImageReference`, до 9 изображений | UNKNOWN |
| Маска | Fun ControlNet inpaint; белый генерирует, чёрный сохраняет условие | UNKNOWN; не гарантия точного сохранения пикселей |
| Depth / contours / pose | Один подготовленный RGB control video → нативный VAE → Union 2.0 | UNKNOWN |
| Создание Canny | Реальная подготовка OpenCV в движке | Проверено отдельно от H3 |
| Извлечение depth из видео | Отдельный preprocessing; не встроено в H3 | Зависит от выбранного preprocess backend |
| Камеры / 3D / tracking points | Экспортированные raster controls; сырые матрицы не подаются | Прямой геометрической гарантии нет |
| Конечный/стартовый кадр | RGB anchor в inpaint-video, маска 0 в соответствующем кадре | UNKNOWN; не эквивалент отдельному FL2VA checkpoint |
| Source + маска + depth | Ref2VA layout с target control rows в адаптере | Экспериментальная комбинация |
| Depth + edges одновременно | Не поддерживается; выбор одного потока | Отклоняется при валидации |
| Звук | Нативный audio VAE → PCM16 checkpoints → AAC в итоговом MP4 | Контракт форм проверен по source; mux проверен реальным FFmpeg |

Выход — RGB кадры и stereo audio, затем MP4 H.264/AAC. H3 использует 24 FPS,
размеры кратны 32, временная сетка `17*n+5`. Размер автоматически берётся из
исходника и приводится к сетке; длинная сторона ограничена 1344 в текущем профиле.

Части не превышают 226 кадров (9,417 секунды). Адаптер сохраняет 124 кадра как минимум базового Ref2VA профиля;
отдельная upstream ControlPipeline допускает более короткое видео. Поэтому короткий последний отрывок дополняется повтором последнего
входного кадра и обрезается после decode. Исходник, маска и controls режутся на
одном clock, предыдущий RGB-кадр передаётся следующим anchor. Дубликат границы
не попадает в сборку. Возобновление H3 — с последней законченной части;
сохранение промежуточного шага H3 пока не реализовано.

## Чем отличается от рецепта в видео

Workflow автора использует Comfy Ref2VA `int8_convrot`, Qwen3-VL `nvfp4`,
video/audio VAE, Union ControlNet и Turbo v4 LoRA. Там есть режим 8 шагов
Euler/beta с Turbo и финальный 50-шаговый режим res_multistep/simple.
Наш путь использует нативные BF16 checkpoints и upstream scheduler;
Comfy quant files и Turbo LoRA сюда не загружаются. Число 8 не означает
поддержку Turbo. **Равенство качества и скорости не установлено.**

## Среда и место

Изолированная проверочная среда: Python 3.13, Torch 2.8.0+cu128,
Transformers 4.57.1, Diffusers 0.35.1, Accelerate 1.11.0.
Windows-импорт всего VideoX-Fun требует Triton; проверен
`triton-windows==3.4.0.post21`. Все зависимости — `requirements-h3.txt`.
`pip check` прошёл. На этой машине Torch переиспользован из старой среды через
локальный `.pth`; установочный скрипт для пользователей устанавливает Torch отдельно.
Чистая установка на другом ПК **UNKNOWN**.

Pinned Hub metadata: native model files **144 051 157 680 байт**, control repo
**13 551 667 086 байт**, вместе **157 602 824 766 байт** (без runtime/результатов).
Это размер файлов, не измерение RAM/VRAM. Загрузчик проверяет свободное место
и оставляет дополнительно 5 GiB. В момент проверки на D: было
131 502 993 408 байт; недоставало примерно 31,5 GB с резервом. Веса не скачивались.

Минимум RAM/VRAM, peak memory, throughput и качество: **UNKNOWN**. Подтверждённые
старые генерации VACE на 4 GB не являются тестами H3. Перед развёртыванием нужен
полный GPU-тест с измерениями загрузки encoder, transformer, VAE и decode.
BF16 отклоняется на GPU без поддержки; можно выбрать FP16.

## Проверки и запуск

```powershell
.\install_h3_runtime.ps1
.\download_h3_models.ps1 -CheckOnly   # только metadata и свободное место
.\download_h3_models.ps1              # реальные веса, после успешной проверки
.\.venv\Scripts\python.exe studio_app.py --config config/h3.json --port 0
D:\AI\VFXH3Runtime\Scripts\python.exe -m unittest tests.test_h3_native
```

Проверены все **144 control tensor names/shapes** из удалённого safetensors
header: нет missing/unexpected/mismatched. Прочитаны только 16 056 байт заголовка,
payload не загружался. Малый CPU forward реальных upstream классов проходит;
нулевые control gates воспроизводят base forward. Эти проверки не заменяют
pretrained inference и не определяют достаточный GPU.

Для приёмки: полный load → source-only → mask-only → depth → source+mask+depth →
references → boundary anchors → две части с audio → cancel/resume. Сравнить
с рецептом автора на одинаковом исходнике и seed; записать peak RAM/VRAM и время.

H3 распространяется по [отдельной лицензии модели](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE).
Открытость кода VFX Studio не меняет условий весов, ControlNet и зависимостей.
