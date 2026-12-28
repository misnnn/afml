# AFML - Фреймворк финансового машинного обучения по Маркосу Лопесу де Прадо

🌐 **Язык / Language:** [English](README.md) | **Русский**

Модульная реализация методологий из книги **Маркоса Лопеса де Прадо** *«Advances in Financial Machine Learning»* (AFML) для торговли бессрочными крипто-фьючерсами.

Торговый движок (`scripts/run_bot.py`) работает локально в консоли, пишет лог в `bot_events.jsonl` и предоставляет единый класс-хук `BotEventHandler`, к которому можно подключить свой Telegram, Discord или вебхук.

---

## Как работает алгоритм (пошагово по главам AFML)

1. **Информационные долларовые бары (`src/afml/bars.py` - Глава 2):**
   Обычные временные свечи (`1m`, `1h`) избыточно сэмплируют спокойный рынок и недостаточно подробно - периоды высокой волатильности, что порождает тяжёлые хвосты и автокорреляцию. `BinanceKlineFetcher` сворачивает сделки в **Dollar Bars** с адаптивным порогом (скользящий дневной долларовый объём за 7 дней) и автоматически калибрует оптимальную частоту баров в день (`50..110`), минимизируя эксцесс (kurtosis), отклонение от нормальности Харке - Бера и серийную автокорреляцию.
2. **Стационарность с сохранением памяти и микроструктура (`src/afml/features.py` - Главы 5 и 19):**
   - **Фиксированное дробное дифференцирование (FFD):** обычное взятие разности (`d = 1`) делает ряд стационарным, но полностью стирает долгосрочную память о цене. С помощью быстрой свёртки БПФ (`fftconvolve`) функция `stationarize()` находит минимальный дробный порядок d ∈ (0, 1), при котором ряд проходит тесты **ADF** и **KPSS**, сохраняя память о тренде.
   - **Признаки потока ордеров:** Close Location Value (`CLV`), дисбаланс потока ордеров (`OFI_25`), вероятность информированной торговли (`VPIN_25`), интенсивность сделок (`TI`), логарифм среднего размера сделки (`log_ATS`), волатильность Паркинсона и эффективность движения Кауфмана.
3. **CUSUM-фильтр и разметка Тройного барьера (`src/afml/labeling.py` - Главы 2, 3 и 4):**
   - **Симметричный CUSUM-фильтр:** ускоренный через Numba фильтр событий, фиксирующий структурные сдвиги при превышении кумулятивным отклонением лог-цены динамического порога \(h \cdot \sigma_t\).
   - **Первичная модель (`generate_primary_signals`):** определяет только направление сделки \(\text{side} \in \{-1, +1\}\) по согласованию быстрой/медленной EMA и OFI.
   - **Метод тройного барьера (`triple_barrier`):** моделирует реалистичный вход лимитным ордером на откате в окне `fill_window` баров, выставляет барьеры Take-Profit (2.5σ), Stop-Loss (2.0σ) и вертикальный временной барьер, после чего формирует бинарную метку **Meta-Labeling** (`meta_label = 1`, если чистая доходность сделки после комиссий положительна).
   - **Веса уникальности примеров (`calc_sample_weights`):** строит матрицу одновременных сделок во времени и взвешивает каждый пример обратно пропорционально числу пересечений, чтобы градиентный бустинг не переобучался на дублирующихся интервалах.
4. **Кросс-валидация без утечек и мета-ансамбль (`src/afml/models.py` - Главы 3.6, 6 и 7):**
   `PurgedEmbargoSplit` удаляет из обучающей выборки все примеры, чьи барьеры `[t, t1]` пересекаются с тестовым фолдом (**Purging**), и добавляет защитный буфер после теста (**Embargo**). Гиперпараметры подбираются через Optuna, а вероятности классификаторов `LightGBM + XGBoost + CatBoost` смешиваются минимизацией взвешенного Log-Loss.
5. **Управление размером ставки и диагностика переобучения (`src/afml/bet_sizing.py`, `src/afml/validation.py` - Главы 10, 11, 12 и 14):**
   - **Bet Sizing по вероятности:** переводит калиброванную вероятность успеха \(p \in [0, 1]\) в дискретизированный множитель ставки \(m = 2\Phi\left(\frac{p - 0.5}{\sqrt{p(1-p)}}\right) - 1\), который накладывается поверх волатильностного лимита риска (`RiskManager`).
   - **CPCV, PBO и DSR:** восстанавливает \(\phi = \binom{N-1}{k-1}\) полных OOS-траекторий эквити методом **Combinatorial Purged Cross-Validation**, оценивая **вероятность переобучения бэктеста (PBO)** и **Deflated Sharpe Ratio (DSR)** с поправкой на ненормальность и множественный перебор.

---

## Структура репозитория

```text
afml/
├── notebooks/
│   └── afml_walkthrough.ipynb   # Интерактивный ноутбук со всем функционалом и графиками
├── scripts/
│   ├── train.py                 # Консольный пайплайн: Dollar Bars -> Разметка -> Optuna -> CPCV
│   └── run_bot.py               # Локальный консольный бот с расширяемым BotEventHandler
├── src/afml/
│   ├── __init__.py              # Публичный API пакета
│   ├── config.py                # Пути, список стационарных фичей, логгер
│   ├── bars.py                  # Загрузчик Binance и калибровка Dollar Bars
│   ├── features.py              # FFD-стационаризация и микроструктурные признаки
│   ├── labeling.py              # CUSUM, Triple Barrier, Meta-Labeling, Sample Weights
│   ├── models.py                # PurgedEmbargoSplit, Optuna, мета-ансамбль классификаторов
│   ├── bet_sizing.py            # AFML Bet Sizing и RiskManager
│   ├── validation.py            # Walk-Forward симулятор, CPCV, PBO, PSR / DSR
│   ├── execution.py             # Клиент исполнения ордеров Bybit V5 Linear
│   └── plotting.py              # Графики сделок с барьерами и OOS-путей CPCV
├── pyproject.toml
├── .env.example
├── .gitignore
├── README.md
└── README.ru.md
```

---

## Быстрый старт

### 1. Установка пакета
```bash
git clone https://github.com<your-username>/afml.git
cd afml
pip install -e .
```

### 2. Интерактивная демонстрация (Jupyter Notebook)
Откройте `notebooks/afml_walkthrough.ipynb`, чтобы запустить весь пайплайн: проверить стационарность признаков, посмотреть графики сделок с уровнями Take-Profit / Stop-Loss и построить распределение Sharpe Ratio по CPCV.

### 3. Обучение и валидация из консоли
```bash
python scripts/train.py --ticker BTCUSDT --days 500 --trials 20 --top-q 15
```
Обученные модели (`models.joblib`) и калиброванные пороги (`meta.json`) сохранятся в папку `artifacts/BTCUSDT/`.

### 4. Запуск локального консольного бота
```bash
cp .env.example .env
# BYBIT_API_KEY и BYBIT_API_SECRET в файле .env

# По умолчанию запускается на Bybit Demo
python scripts/run_bot.py --tickers BTCUSDT ETHUSDT SOLUSDT BNBUSDT
```

### Подключение своего Telegram / Discord бота
Все события (`START`, `INIT`, `SIGNAL`, `OPEN`, `CLOSE_TPSL`, `CLOSE_VERTICAL`) проходят через метод `BotEventHandler.on_event(event: dict)` и дублируются в файл `data/logs/bot_events.jsonl`. Чтобы отправлять уведомления в свой Telegram-бот, достаточно унаследоваться от `BotEventHandler` в `scripts/run_bot.py`:

```python
class TelegramEventHandler(BotEventHandler):
   async def on_event(self, event: dict) -> None:
      await super().on_event(event)  # Оставляем вывод в консоль и запись в JSONL
      if event['type'] in {'OPEN', 'CLOSE_TPSL', 'CLOSE_VERTICAL'}:
         await your_tg_bot.send_message(chat_id=CHAT_ID, text=event['message'])
```
