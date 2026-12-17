# Оптимизация настоящего VACE inference

Дата исследования: 2026-10-06. Проверены установленный Diffusers **0.35.1**, Torch **2.8.0+cu128**, Accelerate **1.11.0** и исходный код адаптера. Модель не заменялась, дополнительные веса не скачивались. Документ отделяет точное переиспользование вычислений от приближений, которые меняют результат.

## Реальная последовательность вычислений

`WanVACEPipeline.__call__` выполняет проверку входов, кодирование текста, установку полного расписания scheduler, подготовку video/mask/reference, VAE encode, подготовку масок, создание шумовых latents, последовательный denoising, VAE decode и преобразование в итоговые RGB frames. Текстовые embeddings и conditioning latents уже остаются на execution device на протяжении denoising; штатный pipeline не отправляет их на CPU на каждом шаге.

Основной повторяющийся обмен на слабом GPU — загрузка **весов** каждой выполняемой операции при sequential offload. FP16 параметры именно исследованного merge transformer занимают около **32.3 ГиБ**; это нижняя граница параметров, без activations, VAE и text encoder. На GPU с меньшей свободной памятью полный transformer физически нельзя оставить в VRAM. Решение — сохранять допустимую часть неизменных весов в GPU/RAM cache, а на мощном GPU выбирать component/full residency. Уровень загрузки GPU сам по себе не доказывает, что полезная работа стала быстрее.

Существующее сохранение denoising checkpoints переносит latents и историю UniPC на CPU для реального восстановления после сбоя. Это полезная передача данных, а не случайный round trip. Возвратный перенос происходит при возобновлении; нормальный denoising продолжает использовать текущие GPU tensors. Сравнивать производительность следует при одинаковой политике checkpoints.

Исходные файлы установленной реализации: `D:/AI/VFXRuntime/Lib/site-packages/diffusers/pipelines/wan/pipeline_wan_vace.py`, `models/transformers/transformer_wan_vace.py`, `models/transformers/transformer_wan.py`, `models/attention_dispatch.py`, `models/autoencoders/autoencoder_kl_wan.py`. Эти файлы были прочитаны локально; внешняя документация используется для общих механизмов, а не как доказательство несуществующего API модели.

## Безопасные точки кэширования

| Вычисление | Точный вход и зависимости | Что можно сохранить | Что инвалидирует |
|---|---|---|---|
| Текст | `_get_t5_prompt_embeds(prompt, num_videos_per_prompt, max_sequence_length, device, dtype)`; tokenizer, очистка текста, encoder и его dtype | Итоговые padded embeddings отдельно для positive и negative prompt | Изменение соответствующего текста, модели/tokenizer, precision, sequence length или preprocessing версии |
| RGB/control preprocessing | Содержимое исходного окна, dimensions/FPS, маска, anchors, тип контроля и формат цвета | CPU frames, синхронизированные окна; допустимы готовые нормализованные tensors при совпадении полного ключа | Изменение затронутого входа, синхронизации, размеров или anchors |
| VAE video conditioning | `prepare_video_latents(video, mask, reference_images, generator, device)` | Детерминированные inactive/reactive latents полного окна | Любое изменение video/mask или предыдущего causal context в окне, VAE/model/dtype/tiling |
| VAE reference | `vae.encode(reference[None,:,None,:,:])` после точного letterbox/resize | Posterior либо его исходные parameters, либо mode только в специализированной ветке native `sample_mode='argmax'` | Reference pixels, canvas/resize, VAE/model/dtype/tiling |
| Маска | `prepare_masks(mask, reference_images, generator)`; `8×8` пространственная раскладка, nearest-exact по времени, число references | Готовый mask tensor | Mask pixels/shape, frame count, reference count или temporal/spatial scales |
| Noise | `prepare_latents(..., generator, latents)` | Только исходный шум при совпадении seed/RNG state/shape, либо настоящий checkpoint текущего denoising | Новый запрос/conditioning/seed/schedule; checkpoint другого запроса нельзя применять |
| Декодирование | Финальные latents, VAE/model/dtype/tiling, полный causal decode context | Настоящие завершённые RGB окна и encode reference latents | Изменение финальных latents или decode configuration |

У `WanVACEPipeline.__call__` версии 0.35.1 есть существенное расхождение объявления и реализации: объявлены `prompt_embeds` и `negative_prompt_embeds`, но сначала требуется `isinstance(prompt, str)`, а `check_inputs` одновременно запрещает передавать prompt и prompt_embeds. Поэтому embedding-only вызов в этой версии **не работает без изменения pipeline**. Безопасная точка интеграции кэша — исходный `_get_t5_prompt_embeds`/`encode_prompt`, сохраняя строковый вызов `__call__`; нельзя просто выдумать working prompt-embeds API. Default `__call__` передаёт `max_sequence_length=512`, хотя вспомогательные методы объявляют 226.

`AutoencoderKLWan.encode(x, return_dict=True)` возвращает настоящий `AutoencoderKLOutput(latent_dist=DiagonalGaussianDistribution(h))`; `return_dict=False` — `(posterior,)`. Для универсального кэша следует сохранить исходный `posterior.parameters` и восстановить эту же distribution, а не подменять объект fake latent. В inspected pipeline `retrieve_latents(..., sample_mode='argmax')` вызывает `posterior.mode()`, поэтому VAE conditioning не расходует состояние generator и допускает точное повторное использование. Если будущий backend использует posterior sampling, ключ должен учитывать RNG или cache должен быть отключён.

Хеш исходного содержания лучше получать на CPU до загрузки. Чтение каждого GPU tensor обратно на CPU только ради ключа создаёт тот round trip, который требуется устранить. GPU-side patch updates допустимы для входного staging tensor с известным изменённым диапазоном, но требуют полноценного повторного VAE/denoising для затронутой зависимой ветки.

## Что означает изменение только depth

Native VACE принимает **один** conditioning video stream. Source/depth/edges одновременно не становятся тремя независимыми ControlNet только из-за интерфейса. При замене выбранного depth stream можно переиспользовать неизменные текстовые embeddings и отдельно encoded references, пересчитать preprocessing и VAE conditioning depth, затем **весь зависимый denoising**. Отдельные изменённые пиксели не остаются локальными: VACE blocks используют hidden states, timestep, text и control; attention связывает пространственные и временные tokens.

`vace_patch_embedding(control_hidden_states)` и rope зависят от стабильного входа/shape, но `vace_blocks` и основные blocks зависят от текущих noisy latents и timestep. Точный reuse всех transformer features между шагами либо соседними frames не доказан. TeaCache/FasterCache и подобные решения используют приближения; их нельзя выдавать за вычисление того же результата. Model `CacheMixin` сам по себе не доказывает наличие точного incremental render.

Соседние engine окна связаны с предыдущим **готовым** последним кадром через frame anchor. Поэтому denoising следующего окна не независим и его нельзя вычислить параллельно до получения anchor. CPU decode следующего исходного окна и чтение неизменных весов можно подготовить заранее. Изменение предыдущего результата инвалидирует последующие anchors и окна.

## Матрица 21 запрошенной оптимизации

В колонке реализации указан реально допустимый механизм; `UNKNOWN` означает отсутствие измеренного доказательства ускорения/совместимости. Не все пункты являются настройками, которые можно одновременно включить.

| № | Запрос | Реальный механизм и состояние | Ограничение/проверка |
|---|---|---|---|
| 1 | GPU residency | Native `.to('cuda')` и сохранение неизменных weights/tensors; bounded GPU cache для offload | Полная residency только после проверки свободной VRAM и параметров всех компонентов + reserve; activations зависят от запроса |
| 2 | Adaptive offload | Sequential/component/full режимы; memory admission по фактическим byte counts | Выбор режима — консервативная оценка, не гарантия отсутствия OOM; нельзя менять Accelerate hooks внутри операции |
| 3 | Tensor cache | Точные keys и immutable bounded prompt/reference/VAE caches | Cache hit только при всех совпавших зависимостях; нет cached final denoising для изменённого conditioning |
| 4 | Dependency graph | Независимые text/reference/mask/control ключи; invalidate дочерних стадий | Изменение depth не требует повторного text encode, но требует зависимого denoising |
| 5 | Prefetch CPU | Ограниченное чтение следующего веса/окна одним background task | Не читать весь checkpoint в RAM; cancellation и давление памяти должны освобождать task/cache |
| 6 | RAM→VRAM preload | Pinned источники, nonblocking H2D, admission по свободной памяти | Нельзя освобождать/менять pinned source до завершения CUDA event; 4 ГБ не запрещают оптимизацию, но уменьшают допустимый budget |
| 7 | CUDA streams | Отдельный copy stream с событиями `wait_event`/`record_stream` | Вычисления VAE/transformer не запускаются конкурентно на одном mutable pipeline без доказанной reentrancy |
| 8 | Parallel chunks | Параллельная CPU подготовка; VAE spatial tiling и внутренние temporal blocks | Neighbor denoising зависит от anchor, а spatial/temporal attention не допускает произвольного независимого разрезания |
| 9 | Dynamic batching | `batch=1` — реальный контракт этой версии WanVACE | `num_videos_per_prompt != 1`, video batch>1 и список generator прямо отвергаются native кодом; многовидео batching не реализован |
| 10 | GPU tensor updates | Запись небольшого staging диапазона на CUDA может убрать полный повторный upload | Нет доказанного exact patch inference: global attention и causal VAE требуют пересчёта зависимых features |
| 11 | Kernel fusion | SDPA уже объединяет attention; `torch.compile`/QKV fusion условно возможны | Сначала trace горячих kernels; dynamic hooks/offload, разные shapes и memory overhead требуют отдельного benchmark. Не включено на основании предположения |
| 12 | Attention | `WanAttnProcessor` → `dispatch_attention_fn` native backend → Torch SDPA | Torch выбирает допустимый kernel; SDPA не означает FlashAttention на любом GPU. Не форсировать несовместимый backend |
| 13 | Precision | Transformer FP16; BF16 только при физической поддержке; FP32 exceptions/VAE; inference_mode | TF32 действует на Ampere+ FP32 операции и меняет точность; GTX1650 не поддерживает hardware BF16/TF32. Ускорение и качество иных precisions UNKNOWN |
| 14 | VAE | Native tiling, отдельные encode/reference caches, optional residency | Local Wan VAE поддерживает slicing только batch axis: при batch1 пользы нет. CPU causal feature cache не переносится между независимыми encode/decode |
| 15 | Custom CUDA kernels | Не добавлены | UNKNOWN, пока trace не выявит горячую операцию, для которой стандартный kernel недостаточен; kernel ради процента GPU не улучшает inference |
| 16 | Temporal cache | Внутренний causal VAE cache плюс готовые windows/anchors | Соседний frame имеет иной context; повторное применение его скрытых states без полного causal key меняет результат |
| 17 | Progressive final render | Публикация только реально завершённых decoded windows/frames | Denoising preview не выдаётся за final; final chunk появляется после настоящего denoising+VAE decode |
| 18 | Memory manager | Immutable bounded RAM/VRAM caches, reserve, eviction, actual H2D/disk counters | Не проводить GPU→CPU возврат immutable weights при eviction: они остаются в checkpoint/RAM; keep activations headroom |
| 19 | Scheduler hardware | Измеренная память, выбранный режим, thread/resource controls, pressure feedback | Загрузка не цель сама по себе; CPU/GPU/PCIe/disk bottlenecks измеряются отдельно, искусственная нагрузка не создаётся |
| 20 | Multi-GPU | Diffusers/Accelerate device_map — отдельный conditional путь | Current adapter sequential hooks привязаны к одному execution device; нельзя смешивать device_map с cpu_offload hooks. Реальная multi-GPU совместимость/ускорение **UNKNOWN**, hardware тест не выполнен |
| 21 | Постоянный benchmark | Core wall/resource recorder; native optional CUDAevents/Kineto; counters; raw RGB comparison | Сравнивать одинаковые input/model/seed/steps/dtype/checkpoint policy. Timings nested stages нельзя суммировать; device utilization не принадлежит исключительно приложению |

## Мониторинг входов и «реалтайм»

CPU watcher может обнаружить изменение исходного файла и вычислить новый content identity. Он должен дождаться стабильного файла, не принимать частично записанное видео за готовое и не менять работающий CUDA tensor посреди denoising. Новая coherent input revision запускает новый зависимый расчёт; предыдущие финальные frames относятся к прежней revision. UI может одновременно показывать настоящие завершённые frames и события обновления, но это не доказывает низкую задержку полного VACE render.

**Настоящий full-frame realtime inference 14B этой модели на исследованном GPU не доказан.** Обещание «пересчитать только изменённые пиксели и сохранить тот же финальный результат» не следует из архитектуры global attention. Safe incremental preprocessing и быстрый exact cache hit полезны; они не делают denoising локальным. Этого ограничения нельзя скрыть отдельным fake preview.

## Измерение и исходный benchmark

`src/core/benchmark.py` не зависит от модели/Torch. Он собирает wall intervals, явные transfer/cache counters, реальные worker CPU/RAM и optional sampled device GPU utilization. `compare_benchmarks` требует одинаковый non-null workload и completed status. `compare_rgb_frames` сравнивает **raw final RGB**, SHA256, MSE/maxabs и PSNR численного drift; semantic/temporal quality остаётся UNKNOWN. MP4 byte comparison не подходит для проверки тензорной эквивалентности из-за контейнера и lossy codec.

`src/models/vace_skyreels/profiling.py` измеряет реальные `_get_t5_prompt_embeds`, preprocessing, `prepare_video_latents`, masks, noise, VAE encode/decode, transformer и scheduler. CPU wall mode не синхронизирует GPU на каждом шаге. Опциональный CUDA event mode ждёт измеренную работу один раз при завершении; event intervals включают stream gaps и не равны kernel busy time. Optional `torch.profiler` экспортирует Chrome trace; профилированные и обычные запуски следует сравнивать отдельно из-за overhead.

Предыдущий фактический baseline из `docs/turbo-native-validation.json` / `work/turbo-validation/native-report.json`: свежий native **32×32, 1 frame, 1 denoising step**, около **489.44 секунд**, peak Torch allocated **313.9 МиБ**, peak reserved **424 МиБ**. Это cold run с CPU UMT5/offloaded weights и реальной записью MP4, а не воспроизводимый quality/performance baseline для обычного видео. Sampled peak GPU utilization 43% относится ко всему устройству и не является sustained utilization. Для before/after нужны одинаковые исходные файлы, seed, precision, resource limits и состояние cache; cold и warm следует публиковать отдельно.

Проверка инфраструктуры: 9 lightweight unit tests (core recorder/comparison и wrappers), отдельный настоящий CUDA test с Event, allocator peak, optional Kineto export и проверкой неизменного результата обычной CUDA операции. Этот test не заявляет VACE inference или ускорение модели. Данные настоящего model before/after следует сохранять отдельно вместе с scope; не переносить toy/one-frame численные результаты на полноразмерный VFX.

## Первичные источники

Общие рекомендации по SDPA/precision/compile: [Diffusers 0.35.1 Accelerate inference](https://huggingface.co/docs/diffusers/v0.35.1/optimization/fp16). Placement/offload/tiling и несовместимость hooks/device_map: [Diffusers 0.35.1 Memory](https://huggingface.co/docs/diffusers/v0.35.1/optimization/memory). Методы native Wan: [Diffusers Wan](https://huggingface.co/docs/diffusers/v0.35.1/api/pipelines/wan).

Правила CUDA streams, асинхронных копий, событий и TF32: [PyTorch 2.8 CUDA semantics](https://docs.pytorch.org/docs/2.8/notes/cuda.html). Trace/export: [PyTorch 2.8 profiler](https://docs.pytorch.org/docs/2.8/profiler.html). Использованы inspected local sources при расхождении общих docs и versioned implementation (в частности slicing и prompt_embeds).
