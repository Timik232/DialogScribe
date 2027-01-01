# DialogScribe

[DialogScribe](https://github.com/Timik232/DialogScribe) — веб-приложение для транскрипции аудио и видео с анализом на базе LLM.

Транскрипция выполняется через **LiteLLM-шлюз (GigaAM)**, диаризация спикеров — через **pyannote** (локально, GPU), аналитика (саммари, майндмапы, инсайты, чат) — через **OpenAI-совместимый API**.

## Возможности

- **Транскрипция** аудио и видео через LiteLLM-шлюз (GigaAM, облачная ASR)
- **Диаризация спикеров** через pyannote/speaker-diarization-3.1 (локально, NVIDIA GPU)
- **Аналитика на базе LLM**: саммари, майндмапы, инсайты, чат с транскрипцией
- **Веб-интерфейс** на SvelteKit с авторизацией пользователей
- **OpenAI-совместимый API** — можно подключать любую совместимую модель (gpt-4.1, gpt-4o-mini и др.)
- **Экспорт** в TXT, JSON, SRT, VTT, DOCX
- **Шаблоны** промптов и автопотоки (autoflow)
- **Отслеживание использования** с лимитами для пользователей
- **Vault Agent** для безопасного управления секретами

## Архитектура

```
┌─────────────────────────────────────────────┐
│  Frontend (SvelteKit SPA)                    │
│  ↳ Статический билд, отдаётся FastAPI        │
├─────────────────────────────────────────────┤
│  Backend (FastAPI)                           │
│  ↳ /api/transcribe — транскрипция            │
│  ↳ /api/summary, /api/mindmap, /api/insights │
│  ↳ /api/chat, /api/models                   │
│  ↳ /v1/audio/transcriptions (OpenAI-формат)  │
│  ↳ Auth, Admin, Exports, Templates, Usage    │
├─────────────────────────────────────────────┤
│  LiteLLM-шлюз (GigaAM, ASR)   ← облако       │
│  OpenAI-compatible LLM API    ← облако       │
│  pyannote diarization         ← локально, GPU│
├─────────────────────────────────────────────┤
│  SQLite + Alembic миграции                   │
│  HashiCorp Vault Agent (секреты)             │
└─────────────────────────────────────────────┘
```

## Запуск через Docker

### Требования

- Docker + Docker Compose
- NVIDIA GPU + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
- HuggingFace токен с доступом к моделям pyannote

### Поиск и чат по встречам

В «Моих расшифровках» можно фильтровать записи по названию или тексту,
дате сохранения и тегам. Обе календарные даты включены, границы дня
определяет браузер. В карточке встречи добавьте и сохраните до 20 личных
тегов (до 40 символов каждый). Если выбрано несколько тегов, нужны все.
Теги не меняют версию расшифровки и не попадают в публичные ссылки.

«Чат по библиотеке» ищет по всем записям владельца или по текущей выборке,
а не только на открытой странице. Текстовый поиск ранжирует фрагменты по
словам вопроса и предыдущему вопросу, учитывает заголовки, теги и имена.
Модель получает вопрос, до 8 предыдущих вопросов пользователя и до 16 фрагментов актуальных
расшифровок, не аудио и не историю правок. При широком запросе ответ
основан на выборке, а не на сплошной проверке каждого решения. Ссылки
ведут к встрече и при наличии надёжной разметки — к реплике.
Проверяйте выводы по источникам: наличие номера не гарантирует точность ответа.

Опциональный [гибридный поиск](docs/design/library-hybrid-rag.md) объединяет
русский полнотекстовый поиск PostgreSQL и pgvector/HNSW через RRF.
Он выключен по умолчанию. При включении сервис эмбеддингов обрабатывает вопросы
и тексты расшифровок всех владельцев. Отдельно можно включить BGE для уточнения
порядка найденных фрагментов. Модель ответа видит только итоговую выборку.

Для гибридного режима установите расширение `vector` **до** миграции `018_library_chunks`.
Список и чат используют
одинаковые границы `date_from` (включительно) и `date_to` (исключительно)
с часовым поясом. Список принимает повторяемый параметр `tag`, а
`POST /api/library/chat` — JSON с `question`, `history`, `tags`, `q`
и границами дат. Подсказки — `GET /api/library/tags`, замена набора —
`PUT /api/saved-transcriptions/{id}/tags` с `{"tags":["Релиз"]}`.

### Словарь, важные моменты и редактор

- **Профиль → Обработка транскрипции.** Задайте правильное написание и
  варианты распознавания, например `Kubernetes` ← `кубер нетис`. До 300 терминов
  и 10 вариантов на термин. Словарь личный. Совпадения проверяются без учёта
  регистра, по границам слов, сначала длинные; результат подстановки не
  обрабатывается повторно в этом проходе. Включённый словарь защищает
  термины и варианты от удаления. Это правка текста после ASR, а не
  обучение модели.
- **Обработка текста.** Очистка выключена по умолчанию, словарь включён.
  Профиль задаёт значения по умолчанию; перед обработкой их можно изменить.
  Очистка работает локально по правилам, без вызова LLM. Она учитывает
  цитаты, инициалы, сокращения, границы реплик одного спикера, восстанавливает
  регистр и пунктуацию рядом с удалённым фрагментом. Она не пересказывает
  текст и может оставить спорные слова, особенно без пунктуации.
- **Live → Начать сессию → Начать запись.** «Отметить момент» ставит точку.
  «Начать важный интервал» открывает диапазон, повторное нажатие закрывает
  его. Паузы не увеличивают время записи. Сохраните расшифровку, чтобы
  сохранить и метки. Обработка текста Live выполняется при сохранении.
- **Мои расшифровки.** В редакторе можно изменить реплики, спикеров и
  таймкоды, применить словарь к старому тексту и вернуться к предыдущей версии.
  Хранятся оригинал и до 20 последних предыдущих версий. При одновременной
  правке в разных вкладках устаревшая версия не перезапишет свежую.
  Ранее созданный анализ после изменения помечается устаревшим.

Миграция `015_transcript_studio` добавляет настройки, отметки и историю
версий. Публичная ссылка не выдаёт личные заметки к отметкам, историю и
устаревший анализ. Откат миграции удаляет эти новые данные.

### Восстановление файловой транскрипции

Страница `/transcribe` показывает этап, число сохранённых частей ASR и число
спикеров после разметки. Страницу можно закрыть: при возвращении опрос
возобновляется. После ошибки ASR кнопка «Повторить обработку» доступна
в течение 24 часов с момента отказа. Загружать аудио повторно не нужно.
При смене режима разметки появляется предупреждение.

Для `/api/jobs` нужны миграция `014_job_checkpoints`, постоянный каталог
`JOB_STORE_DIR` (по умолчанию `data/jobs`) и **один процесс API**.
Порядок восстановления, хранение аудио и ограничения:
[диаризация и устойчивость транскрипции](docs/design/diarization-reliability.md).

### Настройка HuggingFace (для диаризации)

1. Создайте токен на [HuggingFace](https://huggingface.co/settings/tokens) (права "Read")
2. Примите условия использования моделей:
   - [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
   - [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
   - [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)

### Конфигурация

```bash
cp .env.example .env
```

Отредактируйте `.env`:

```env
# ASR — LiteLLM-шлюз (GigaAM)
LITELLM_API_KEY=your_litellm_api_key_here
LITELLM_URL=https://litellm.komolov.synology.me
LITELLM_MODEL=gigaamv3-generation

# Диаризация — pyannote (локально)
HF_TOKEN=your_huggingface_token_here

# LLM — OpenAI-совместимый API
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4.1
LLM_MODELS=gpt-4.1,gpt-4o-mini
LLM_API_KEY=your_openai_api_key_here

# API-ключ для авторизации (опционально)
API_KEY=your-api-key-here

# Лимит загрузки (МБ, по умолчанию 2048 — единое значение с docker-compose, фронтендом и кодом)
MAX_UPLOAD_SIZE_MB=2048
```

### Сборка и запуск

**Production:**

```bash
docker compose build
docker compose up -d
```

Приложение будет доступно на `http://localhost:7860`.

**Dev-режим (порт 7860 на хост, без GPU, без Vault):**

```bash
docker compose -f docker-compose.dev.yaml up -d --build
```

**Индекс Python-пакетов в Docker-сборках:** по умолчанию зависимости ставятся через LAN-зеркало devpi (build-arg `PIP_INDEX_URL` во всех Dockerfile), поэтому обычные команды выше работают в LAN. Вне LAN передайте публичный индекс отдельным шагом `build` (у `up --build` нет `--build-arg`):

```bash
docker compose build --build-arg PIP_INDEX_URL=https://pypi.org/simple
docker compose up -d

# dev-режим
docker compose -f docker-compose.dev.yaml build --build-arg PIP_INDEX_URL=https://pypi.org/simple
docker compose -f docker-compose.dev.yaml up -d
```

Production-образы собирает только Jenkins.

Для запуска тестов (900+ тестов, не требуют GPU/HF-токен):

```bash
HOME=/tmp PYTHONUSERBASE=$HOME/.local JWT_SECRET=ci-test-only python -m pytest -q -m "not slow and not requires_gpu and not requires_hf_token and not requires_model"
```

### Vault Agent

Для управления секретами используется HashiCorp Vault Agent (sidecar-контейнер). Конфигурация находится в `vault/`. Секреты (GRADIO_USERNAME, GRADIO_PASSWORD и др.) инжектируются через entrypoint.sh при старте.

## API Endpoints

| Endpoint | Описание |
|----------|----------|
| `POST /v1/audio/transcriptions` | OpenAI-совместимая транскрипция — **выключена по умолчанию** (503; включается `V1_API_ENABLED=true` + `API_KEY`) |
| `POST /api/transcribe` | Транскрипция с расширенными параметрами |
| `POST /api/summary` | Генерация саммари (LLM) |
| `POST /api/mindmap` | Генерация майндмапа (LLM) |
| `POST /api/insights` | Извлечение инсайтов (LLM) |
| `POST /api/chat` | Чат с контекстом транскрипции |
| `WS /api/live-hints/ws` | Live-подсказки в реальном времени (WebSocket; JWT в первом текстовом кадре; ошибки протокола — close-коды 44xx) |
| `WS /api/autoflow/ws` | Автопоток транскрипции+аналитики (WebSocket; JWT в первом текстовом кадре; лимиты — terminal-событие `limit_exceeded`) |
| `GET/PUT /api/settings/asr-provider` | Настройка ASR-провайдера пользователя (litellm; легаси-значения резолвятся в litellm) |
| `GET /api/models` | Список доступных LLM-моделей |
| `/api/saved-transcriptions` | CRUD сохранённых транскрипций + share-ссылки (`/api/share/{share_id}` — публичный доступ без auth) |
| Auth routes | Регистрация, логин, refresh/logout, восстановление пароля (rate-limited) |
| Admin routes | Управление пользователями, лимитами |
| Export routes | Экспорт в TXT, JSON, SRT, VTT, DOCX, PDF |

Ошибки API возвращают стабильный код + `correlation_id` (заголовок `X-Correlation-ID` на каждом ответе) — детали остаются в серверных логах.

Для обоих WebSocket endpoint первый текстовый кадр в течение 10 секунд должен содержать JSON `{"token": "..."}`. JWT в query-параметре не поддерживается и отклоняется (close `4400`). Таймаут первого кадра закрывает соединение с кодом `4408`, недействительный JWT — `4401`. Заголовок `Origin` также проверяется: разрешены same-origin и origins из `WS_ALLOWED_ORIGINS`; остальные запросы закрываются с кодом `4400`.

## Переменные окружения

| Переменная | Описание | По умолчанию |
|------------|----------|--------------|
| `LITELLM_API_KEY` | Ключ ASR-шлюза (fallback: `LLM_API_KEY`) | — |
| `LITELLM_URL` | URL LiteLLM-шлюза для ASR | `https://litellm.komolov.synology.me` |
| `LITELLM_MODEL` | Модель ASR | `gigaamv3-generation` |
| `HF_TOKEN` | HuggingFace токен (pyannote) | — |
| `LLM_BASE_URL` | URL OpenAI-совместимого API | `https://api.openai.com/v1` |
| `LLM_MODEL` | Модель LLM по умолчанию | `gpt-4.1` |
| `LLM_MODELS` | Список доступных моделей (через запятую) | `gpt-4.1,gpt-4o-mini` |
| `LOCAL_LLM_MODELS` | Модели на собственном инференсе — пометка «(локальная)» в списке моделей UI (через запятую). Дефолт — стабильный алиас `timur_model`, а не имя конкретного бэкенда | `timur_model` |
| `LLM_API_KEY` | Ключ API для LLM | — |
| `SUMMARY_STRATEGY` | `auto`: полный контекст при известных лимитах; `legacy`: чанки по 3000 | `auto` |
| `SUMMARY_MODEL_METADATA` | `auto`: запрос /model/info для хостов litellm.*; `on`: для явно настроенного шлюза; `off`: без запроса метаданных | `auto` |
| `SUMMARY_MODEL_LIMITS` | JSON лимитов по алиасам: context_tokens, input_tokens, output_tokens. Использовать только проверенные лимиты всех бэкендов алиаса. | — |
| `MAX_CONCURRENT_SUMMARY_JOBS` | Сколько пересказов (фоновые задания `/api/summary/jobs`) считаются одновременно; остальные ждут в очереди | `2` |
| `SUMMARY_JOB_TTL_S` | Сколько секунд завершённый пересказ доступен для опроса; хранится только в памяти процесса (в БД не пишется, при перезапуске пропадает) | `7200` |
| `MAX_ACTIVE_SUMMARY_JOBS_PER_USER` | Сколько пересказов (в очереди + считающихся) один пользователь может держать одновременно; сверх — 429 | `2` |
| `SUMMARY_JOB_MAX_FINISHED_PER_USER` | Сколько завершённых пересказов на пользователя держится в памяти для опроса (старейшие вытесняются) | `20` |
| `SUMMARY_JOB_MAX_FINISHED` | То же на всех пользователей | `500` |
| `APP_TIMEZONE` | Часовой пояс (IANA) для дат, которые сервер сам пишет в текст: заголовки расшифровок по умолчанию (ручное сохранение без LLM, автосохранение после обработки, autoflow). БД и API хранят UTC, фронт показывает в локальном времени браузера | `Europe/Moscow` |
| `API_KEY` | Bearer-токен для API-авторизации | — |
| `MAX_UPLOAD_SIZE_MB` | Макс. размер загрузки (МБ) | `2048` |
| `DATABASE_URL` | URL базы данных. В development без переменной используется одноразовая SQLite `sqlite+aiosqlite:///./dialogscribe-dev.db` (в CWD); в production (`ENVIRONMENT=production`) переменная **обязательна** — старт упадёт без неё | `sqlite+aiosqlite:///./dialogscribe-dev.db` (только dev) |
| `ADMIN_EMAIL` | Email администратора (начальная загрузка) | — |
| `ADMIN_PASSWORD` | Пароль администратора | — |
| `SMTP_HOST` | SMTP-сервер для email | `smtp.mail.ru` |
| `SMTP_PORT` | Порт SMTP | `465` |
| `LIVE_ASR_MODE` | `window`, `stream` или `pauses`. `stream` включает опциональный потоковый протокол при доступном sidecar; `pauses` — тот же протокол без sidecar: черновики и коммит по паузам на обычном ASR-провайдере | `window` |
| `LIVE_ASR_ENDPOINT` | Адрес sidecar для потокового распознавания | `ws://live-asr:8080` |
| `LIVE_ASR_CANARY_USER_ID` | Пусто — все пользователи; иначе только указанный id | пусто |
| `LIVE_ASR_PREVIEW_INTERVAL` | Только `pauses`: секунды между черновиками одного источника (0,2–5) | `1.0` |
| `LIVE_ASR_MIN_PAUSE_MS` | Только `pauses`: пауза, после которой кусок может быть зафиксирован (200–2000) | `500` |
| `LIVE_ASR_MIN_SEGMENT_MS` | Только `pauses`: минимальная длина куска для коммита по паузе (500–5000) | `2000` |
| `LIVE_ASR_MAX_SEGMENT_MS` | Только `pauses`: потолок буфера, кусок фиксируется и без паузы (3000–15000) | `8000` |
| `LIVE_ASR_MIN_RANGE_DB` | Только `pauses`: минимальный разброс громкого и тихого для адаптивного порога (6–60) | `20` |
| `DIARIZATION_HYBRID_SEGMENTER` | Чем гибридная диаризация (`hybrid`) и режим `segments` (таймкоды фраз без спикеров) режут звук на фразы: `gigaam_vad` — нейросетевой VAD GigaAM v4 (веса внутри образа, ничего не скачивает), `silence` — прежний порог тишины pydub | `gigaam_vad` |
| `DIARIZATION_VAD_MIN_SPEECH_SECONDS` | `gigaam_vad`: минимальная длина фразы, более короткие отбрасываются (0.05–2) | `0.25` |
| `DIARIZATION_VAD_MIN_SILENCE_SECONDS` | `gigaam_vad`: пауза, которая делит звук на фразы (0.1–3) | `0.5` |
| `DIARIZATION_VAD_PAD_SECONDS` | `gigaam_vad`: насколько каждая фраза расширяется в обе стороны (0–1) | `0.3` |
| `DIARIZATION_VAD_MAX_SEGMENT_SECONDS` | `gigaam_vad`: потолок длины фразы, более длинные режутся на равные части (3–60) | `15.0` |
| `DIARIZATION_SPEAKER_COUNT_METHOD` | Как `hybrid` определяет число спикеров, когда оно не задано: `threshold` — кластеризация по косинусной дистанции до порога, `eigengap` — спектральный зазор, `off` — прежнее поведение, всегда 2 спикера | `threshold` |
| `DIARIZATION_SPEAKER_COUNT_THRESHOLD` | `threshold`: дистанция, на которой кластеры перестают сливаться (0.3–0.9) | `0.7` |
| `DIARIZATION_MAX_SPEAKERS` | Потолок числа спикеров при автоматической оценке (2–16) | `8` |
| `DIARIZATION_MIN_CLUSTER_SECONDS` | Минимальная суммарная речь кластера, чтобы он считался отдельным спикером; короткие кластеры уходят ближайшему (0–30) | `5.0` |
| `DIARIZATION_RELIABLE_SEGMENT_SECONDS` | Фразы не короче этой кластеризуются; более короткие получают метку ближайшего центра кластера (0.5–5) | `2.0` |

Режим разметки задаёт параметр `diarization_mode` запроса (`/api/transcribe`, `/api/jobs`, autoflow) или ключ `-d` / `--diarize` CLI (`gigaam-transcribe`, `gigaam-batch`): `none` — сплошной текст одним сегментом; `segments` — обычная транскрибация по фразам с таймкодами, без определения говорящих (тот же сегментатор, что у `hybrid`, эмбеддинги и кластеризация не запускаются, `HF_TOKEN` не нужен); `simple` → `hybrid`; `advanced` → `pyannote` (псевдонимы `simple`/`advanced` принимает только HTTP-слой, CLI говорит словами `hybrid`/`pyannote`). Четыре параметра `DIARIZATION_VAD_*` действуют и на `segments`: пауза между фразами, их минимальная длина и расширение границ — те же, что у гибридной диаризации. Подробности и измерения: `docs/design/segments-mode.md`.

Неверное значение любого из девяти параметров (четырёх `DIARIZATION_VAD_*` и пяти числа спикеров: не число или вне указанного диапазона) при старте логируется предупреждением и заменяется умолчанием — сервис не падает; пустое значение — как незаданное. Потолок `DIARIZATION_MAX_SPEAKERS` обязателен для обоих методов; если ни один кластер не набирает `DIARIZATION_MIN_CLUSTER_SECONDS`, разбиение сохраняется как есть.

Описание Live-потока и его ограничений: `docs/design/live-streaming.md`; контракт и настройка sidecar: `services/live-asr/README.md`; режим без sidecar (коммит по паузам): `docs/design/live-pause-commit.md`; гибридная диаризация, VAD-сегментация и автоматическое число спикеров — измерения и калибровка: `docs/design/hybrid-diarization-quality.md`.

## Структура проекта

```
DialogScribe/
├── api.py                     # Точка входа FastAPI
├── Dockerfile                 # Multi-stage: frontend build + Python runtime
├── docker-compose.yaml        # vault-agent + dialogscribe-web
├── frontend/                  # SvelteKit SPA
│   ├── src/                   # Компоненты, роуты, стили
│   └── build/                 # Статический билд (генерируется)
├── routers/                   # FastAPI роуты
│   ├── transcription.py       # Транскрипция
│   ├── analysis.py            # Саммари, майндмап, инсайты, чат
│   ├── auth.py                # Авторизация
│   ├── admin.py               # Админ-панель
│   ├── exports.py             # Экспорт
│   ├── templates.py           # Шаблоны промптов
│   ├── autoflow.py            # Автопотоки
│   ├── live_hints.py          # Подсказки в реальном времени
│   ├── usage.py               # Отслеживание использования
│   ├── saved_transcriptions.py# Сохранённые транскрипции
│   └── settings.py            # Настройки пользователя (ASR-провайдер)
├── gigaam_transcriber/        # Ядро транскрипции
│   ├── transcriber.py         # GigaAMTranscriber → LiteLLMASRClient
│   ├── diarization.py         # pyannote диаризация
│   ├── litellm_client.py      # Клиент LiteLLM-шлюза (GigaAM)
│   └── ...
├── alembic/                   # Миграции БД
├── vault/                     # Конфигурация Vault Agent
├── data/                      # SQLite база данных (runtime)
└── tests/                     # Тесты
```

## Лицензия

MIT License
