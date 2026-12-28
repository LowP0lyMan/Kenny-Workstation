<div align="center">

<img src="icons/App_logo.png" alt="Kenny Workstation Logo" width="128" height="128" />

# Kenny Workstation

**Ваш локальний та хмарний AI-простір — без зайвого мотлоху.**
Швидке автономне середовище для AI-агента з терміналом, редактором коду, роботою з Office-документами, автоматизацією браузера та локальними GGUF-моделями.

<p>
  <img alt="Platform Windows" src="https://img.shields.io/badge/Windows-10%20%7C%2011%20x64-0078D4?style=flat-square" />
  <img alt="Platform Linux" src="https://img.shields.io/badge/Linux-x86__64%20AppImage-FCC624?style=flat-square&logoColor=000" />
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img alt="FastAPI" src="https://img.shields.io/badge/Backend-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" />
</p>
<p>
  <img alt="Local Models" src="https://img.shields.io/badge/Local%20AI-llama.cpp%20%28CUDA%20%2F%20CPU%29-39E060?style=flat-square" />
  <img alt="Browser Tool" src="https://img.shields.io/badge/Browser-Playwright-2EAD33?style=flat-square" />
  <img alt="UI" src="https://img.shields.io/badge/UI-Local%20Web%20%7C%20No%20Electron-555555?style=flat-square" />
  <img alt="Languages" src="https://img.shields.io/badge/Languages-EN%20%7C%20UK-2ea44f?style=flat-square" />
</p>

<p>
  <a href="#встановлення">Встановлення</a> ·
  <a href="#можливості">Можливості</a> ·
  <a href="#провайдери">Провайдери</a> ·
  <a href="#режими-роботи">Режими</a> ·
  <a href="#запуск-із-вихідного-коду">Запуск із коду</a> ·
  <a href="#приватність-та-безпека">Безпека</a>
</p>

<p>
  <a href="README.md">English</a> · <strong>Українська</strong>
</p>

<!-- За бажанням: додайте скріншот у docs/screenshot.png та розкоментуйте рядок нижче:
<img src="docs/screenshot.png" alt="Kenny Workstation Screenshot" width="900" />
-->

</div>

---

> [!NOTE]
> **Перед першим запуском.** У Windows файл `KennySetup.exe` не має цифрового підпису, тому SmartScreen може показати попередження (`Додатково` → `Виконати в будь-якому разі`). Усі Python-пакети, Playwright Chromium та офіційний бінарник `llama-server` завантажуються автоматично при першому запуску за наявності інтернету (крім необов'язкового **MEGAcmd**).

> [!WARNING]
> **API-ключі та ротація.** Усі ключі зберігаються лише локально у `.kenny/config.json`. Опціональна ротація ключів Google API **вимкнена** за замовчуванням — її використання для обходу лімітів може порушувати умови використання Google. Використовуйте на власний ризик.

---

## Встановлення

### Windows (`KennySetup.exe`)
1. Завантажте `KennySetup.exe` зі сторінки **Releases**.
2. Запустіть `KennySetup.exe` (перемикач мови **УКР / ENG** у правому верхньому куті).
3. Установник перевіряє **Python 3.10+**, дозволяє обрати папку встановлення та створити ярлики на **робочому столі** й у меню **«Пуск»** із чіткою іконкою.
4. Kenny запускається тихо **без консольного вікна** і автоматично завершується, коли ви закриваєте останню вкладку в браузері.
5. Повторний запуск `KennySetup.exe` для вже встановленої копії показує кнопку **«Видалити»**.

### Linux (`Kenny-x86_64.AppImage`)
Зробіть файл виконуваним і запустіть:

```bash
chmod +x Kenny-x86_64.AppImage
./Kenny-x86_64.AppImage
```

Опціональна інтеграція в систему (копіює в `~/.local/bin/`, створює пункт у меню програм та ярлик на робочому столі з іконкою `512×512`):

```bash
./Kenny-x86_64.AppImage --install
./Kenny-x86_64.AppImage --uninstall          # залишити дані користувача
./Kenny-x86_64.AppImage --uninstall --purge  # видалити разом із даними
```

Для мінімальних / headless Linux-систем без FUSE (`libfuse2`):

```bash
./Kenny-x86_64.AppImage --appimage-extract-and-run --headless --host 0.0.0.0 --port 8765
```

> **Примітка для локальних моделей на Debian/Ubuntu:** `llama-server` потребує бібліотеки `libgomp1` (`sudo apt install libgomp1`). Якщо її немає, Kenny повідомить про це автоматично.

---

## Можливості

| Розділ | Що включено |
| --- | --- |
| **AI-агент та чат** | Цикл виклику інструментів із хронологічними картками тексту й команд, розумним автопрокручуванням, перемикачем Thinking/Reasoning та fallback-парсером XML `<invoke>` |
| **Робочий простір проєктів** | Перемикач проєктів, дерево файлів, вбудований редактор коду та універсальна кнопка **«Відкрити»** у системній програмі (`os.startfile` / `xdg-open` / `open`) |
| **Вбудований термінал** | PowerShell / CMD / Bash із чорним/білим списком команд, картками підтвердження в чаті, режимом **Turbo** та копіюванням виводу в один клік |
| **Локальні GGUF-моделі** | Керований `llama-server` (CUDA на NVIDIA GPU, CPU як резерв), окремі записи для кожної квантизації, збереження параметрів генерації та автопродовження довгих відповідей |
| **Office-документи** | Створення й читання **Word (`.docx`)**, **Excel (`.xlsx` зі справжніми формулами)**, **PowerPoint (`.pptx`)** та **Visio (`.vsdx`)** із толерантним парсингом JSON і автовиправленням помилок |
| **Автоматизація браузера** | Легка інтеграція Playwright через компактні знімки Accessibility Tree (`browser_open`, `browser_snapshot`, `browser_click`, `browser_type`, `browser_scroll`, `browser_back`) |
| **Вкладення та візуал** | Перегляд архівів `.zip` / `.7z` / `.rar`, передача зображень Vision-моделям, OCR (`rapidocr-onnxruntime`) та офлайн-рендеринг HTML у PNG/JPG/PDF |
| **Динамічний список моделей** | Завантаження `/models` із кешем на 12–24 год (`models_cache.json`), фільтр `Тільки безкоштовні` / `Усі моделі` та автоматичний пропуск ненастроєних провайдерів |
| **Автозбереження й теми** | Автозбереження всіх налаштувань через 2 секунди, теми Light / Dark / AMOLED та інтерфейс **англійською / українською** |
| **Синхронізація MEGA** | Опціональна синхронізація проєктів через локальний **MEGAcmd** (не обов'язкова) |

---

## Провайдери

Налаштуйте лише потрібних провайдерів у **Налаштуваннях** — ненастроєні відображаються приглушено й не роблять жодного мережевого запиту.

| Провайдер | Тип | Динамічний `/models` | Примітки |
| --- | --- | :---: | --- |
| **Google Gemini (AI Studio)** | Хмара | Так | Опціональна ротація ключів (вимкнена за замовчуванням) + керування Thinking |
| **OpenRouter** | Хмара | Так | Публічний каталог, фільтр безкоштовних моделей за замовчуванням |
| **Groq** | Хмара | Так | Нативний OpenAI-сумісний tool calling, дуже швидкі відповіді |
| **Mistral** | Хмара | Так | Моделі для коду та чату (`codestral-latest`, `mistral-small-latest` тощо) |
| **Cerebras** | Хмара | Так | Високошвидкісний OpenAI-сумісний інференс |
| **Cloudflare Workers AI** | Хмара | Так | Потрібні `Account ID` + `API Token`; не-чат моделі відфільтровуються |
| **Z.ai (Zhipu)** | Хмара | Так | Моделі серії GLM (включно з flash) |
| **Локальні моделі** | Локально | Автоскан | Керований `llama-server` (`.gguf`, окремий запис для кожної квантизації) |

---

## Режими роботи

- **Один провайдер** — працює виключно з обраною моделлю, без тихого перемикання при помилці або вичерпанні квоти.
- **Team Work** — упорядковані списки резерву для **Planners** та **Executors** із захистом від зациклення та прямими слеш-командами:
  - `/planner <запит>` — напряму до ланцюжка Planners
  - `/executor <запит>` — напряму до ланцюжка Executors
  - Без префікса — автоматичний цикл `Planner → Executor`
- **Switch Models** — явний список дозволених моделей, між якими Kenny перемикається лише при `429`, таймаутах або помилках провайдера.

---

## Запуск із вихідного коду

Потрібен **Python 3.10+** (рекомендовано **3.11–3.13**). Базові залежності з `requirements.txt` встановлюються автоматично при першому запуску.

### Windows
```powershell
git clone <repo-url>
cd Kenny
.\start_kenny.bat
```
*(Додайте `--console`, якщо потрібна видима консоль для налагодження.)*

### Linux / macOS
```bash
git clone <repo-url>
cd Kenny
chmod +x start_kenny.sh
./start_kenny.sh
```

Або напряму через Python:
```bash
python3 run.py --host 127.0.0.1 --port 8765
```

---

## Автоматичне встановлення залежностей

Під час першого запуску (за наявності інтернету) Kenny автоматично перевіряє й встановлює:
1. Усі Python-пакети з `requirements.txt` (включно з обробкою PEP 668 на Debian/Ubuntu)
2. Headless **Playwright Chromium**
3. Офіційний бінарник **`llama-server`** (CUDA на NVIDIA GPU, CPU як резерв)

**MEGAcmd** є необов'язковим і автоматично не встановлюється.

---

## Приватність та безпека

- **Без телеметрії:** жодної аналітики чи відстеження.
- **Лише локальне зберігання:** API-ключі, налаштування, чати та кеш моделей залишаються в папці `.kenny/` на вашому ПК.
- **Контроль команд:** потенційно небезпечні команди термінала й дії браузера потребують підтвердження, якщо не увімкнено режим **Turbo**.
- **Чистий репозиторій:** без ключів, сесій, кешу чи особистих шляхів.

---

<div align="center">
  <sub>Kenny Workstation · Python, FastAPI, llama.cpp & Playwright</sub>
</div>
