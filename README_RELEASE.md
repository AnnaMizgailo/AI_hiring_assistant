# Release notes — parser learning and capacity planning

В этом релизе закрыты два критичных пункта аудита:

1. **Нет дублирования навыков по разным графам**
2. **Появился контур дообучения и количественный анализ вычислительных потребностей**

## 1. Каноническая схема профиля

Теперь распарсенный профиль хранит технические сущности **только в `skills`**.

Пример:

```json
{
  "skills": ["Python", "FastAPI", "PostgreSQL", "Docker"],
  "skill_categories": {
    "Python": "technology",
    "FastAPI": "framework",
    "PostgreSQL": "database",
    "Docker": "tool"
  }
}
```

Что изменилось:
- старые параллельные массивы `technologies`, `frameworks`, `tools`, `languages` больше не используются как источник истины;
- категория навыка хранится только как метаданные в `skill_categories`;
- для человеческих языков есть отдельное поле `spoken_languages`.

## 2. Как теперь работает «дообучение»

В релизной версии применён **безопасный production-ready подход**:

### Контур 1. Online adaptation через HR feedback

1. Резюме парсится.
2. HR открывает распарсенный профиль.
3. HR подтверждает результат или правит JSON.
4. Исправленный профиль сохраняется в:
   - `parser_feedback`
   - `parser_training_examples`
5. При следующих разборах система подмешивает похожие подтверждённые кейсы как few-shot примеры.

Это даёт мгновенное улучшение качества **без горячего перетренировывания весов модели в проде**.

### Контур 2. Offline SFT / QLoRA

Подтверждённые примеры можно экспортировать в JSONL и использовать для отдельного планового обучения адаптера.

Поддерживаются два формата экспорта:
- `canonical` — для ручной проверки и хранения gold-dataset
- `sft` — для дальнейшего LoRA / QLoRA обучения

## 3. Новые API endpoints

### Получить текущий parsed profile

`GET /api/documents/{document_id}/profile`

### Сохранить feedback и создать gold-example

`POST /api/documents/{document_id}/parser-feedback`

Body:

```json
{
  "approved": true,
  "corrected_profile": {
    "full_name": "Jane Doe",
    "desired_position": "Senior Python Engineer",
    "skills": ["Python", "FastAPI", "PostgreSQL", "Docker"],
    "skill_categories": {
      "Python": "technology",
      "FastAPI": "framework",
      "PostgreSQL": "database",
      "Docker": "tool"
    },
    "spoken_languages": [],
    "experience": [],
    "education": []
  },
  "notes": "HR исправил пропущенный Docker",
  "create_training_example": true
}
```

### Статистика по обучающим примерам

`GET /api/parser/training/stats`

### Импорт ручного датасета

`POST /api/parser/training/import`

Файл: `.jsonl`

Пример лежит в:

`data/parser_training.sample.jsonl`

### Экспорт датасета

`POST /api/parser/training/export`

Body:

```json
{
  "export_format": "canonical",
  "only_active": true
}
```

### Количественный анализ ресурсов

`GET /api/parser/compute-analysis?current_model_name=qwen3:1.7b&dataset_examples=500&avg_tokens_per_example=1800&concurrent_parsers=2&context_tokens=4096`

## 4. Batch bootstrap для ручной разметки

Добавлен скрипт:

```bash
python bootstrap_parser_dataset.py --input-dir ./resumes --output ./data/parser_bootstrap.jsonl
```

Он:
- проходит по папке с PDF/DOCX/TXT;
- извлекает текст;
- строит стартовый JSON-профиль;
- складывает всё в JSONL для дальнейшей ручной проверки.

## 5. Файлы, добавленные в релиз

- `parser_learning.py`
- `capacity_planning.py`
- `bootstrap_parser_dataset.py`
- `README_RELEASE.md`
- `data/parser_training.sample.jsonl`

## 6. Что протестировано

Локально прогнаны тесты:

```bash
pytest -q
```

Результат:

- 10 tests passed

Также прогнан `py_compile` по основным модулям.

## 7. Практическая рекомендация по релизу

На проде включайте именно такой порядок:

1. **Сразу использовать feedback loop** — это уже даёт прирост качества.
2. **Копить approved examples** до 200–500 примеров.
3. **После этого запускать offline QLoRA** по расписанию.
4. Не пытаться «дообучать веса» синхронно на каждый новый PDF внутри онлайн-запроса.

Этот вариант и технически надёжнее, и проще защищается на аудите.
