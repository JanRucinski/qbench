# qbench: kompromis dokładność–koszt skwantyzowanych LLM dla klasyfikacji tekstu polskiego

Powtarzalne środowisko eksperymentalne do pracy magisterskiej:
*Analiza kompromisu między dokładnością a kosztem obliczeniowym skwantyzowanych otwartych
modeli językowych w zadaniach klasyfikacji tekstu w języku polskim na sprzęcie konsumenckim.*

Cały eksperyment uruchamia **jedno polecenie**:

```powershell
qbench run configs/experiment.yaml
```

Polecenie rozwija siatkę konfiguracji (model × wariant kwantyzacji × zbiór danych × tryb promptu),
uruchamia każde zadanie w osobnym procesie, mierzy jakość i zużycie zasobów, a na koniec
generuje tabele, wykresy frontu Pareto, testy istotności i raport.

Repozytorium zawiera kod środowiska, konfiguracje eksperymentów i tekst kalibracyjny.
Modele, wyniki, binaria llama.cpp i środowisko Pythona nie są wersjonowane: `scripts/reproduce.ps1`
pobiera je i odtwarza.

## Eksperymenty w repozytorium

| Konfiguracja | Wyniki | Zadania | Cel |
|---|---|---|---|
| [configs/experiment.yaml](configs/experiment.yaml) | `results/main/` | 188 | główne badanie: 5 modeli × warianty GGUF i bitsandbytes × PolEmo2.0-IN, CBD × zero-shot, few-shot |
| [configs/prompt_sensitivity.yaml](configs/prompt_sensitivity.yaml) | `results/prompt_sens/` | 32 | wrażliwość na sformułowanie promptu (dwie parafrazy, rozdz. 5.7 pracy) |
| [configs/control_qwen.yaml](configs/control_qwen.yaml) | `results/control_qwen/` | 32 | kontrola dla RQ4: bazowe Qwen2.5 1.5B i 3B, z których powstały małe Bieliki (rozdz. 5.4) |
| [configs/smoke.yaml](configs/smoke.yaml) | `results/smoke/` | kilka | test potoku bez GPU i sieci (backend `dummy`) |

Każde zadanie kończy się statusem `ok`, `spilled` (model nie zmieścił się w VRAM i sterownik zaczął
przelewać pamięć do RAM, co wykrywa `worker.py`) albo `oom`. Statusy `spilled` i `oom` są wynikami,
nie błędami: oznaczają „nie mieści się na tej karcie”.

## Architektura

```
configs/experiment.yaml ──► config.py   rozwinięcie siatki → lista zadań (job) z odciskiem (hash)
                              │
                         runner.py      dla każdego zadania: pomiń, jeśli wynik istnieje (wznawianie),
                              │         w przeciwnym razie uruchom osobny proces (izolacja VRAM)
                              ▼
                         worker.py      dane → prompty → załadowanie modelu → rozgrzewka → pomiar
                     ┌────────┼─────────────┬──────────────┐
                 data.py  prompts.py   backends/*      monitor.py (NVML: VRAM, energia)
                  KLEJ,   szablony,    hf (bitsandbytes), gguf (llama-server z llama.cpp),
                  próbki, parser       dummy (testy)
                              ▼
                  results/<exp>/runs/<job>/summary.json + predictions.jsonl
                              ▼
                         analysis.py    results.csv, Pareto, McNemar / bootstrap F1 + Holm, wykresy, report.md
```

| Moduł | Zadanie |
|---|---|
| [config.py](src/qbench/config.py) | YAML → zadania; skrót `quants: [...]`, dziedziczenie pól modelu, odcisk konfiguracji |
| [data.py](src/qbench/data.py) | ładowanie HF/JSONL/CSV, mapowanie etykiet, deterministyczne próbkowanie, zbalansowane przykłady few-shot, detokenizacja KLEJ |
| [prompts.py](src/qbench/prompts.py) | wiadomości czatu (ten sam prompt dla każdego backendu), odporny parser odpowiedzi |
| [backends/hf.py](src/qbench/backends/hf.py) | transformers + bitsandbytes: `fp16`, `bf16`, `int8`, `nf4`, `fp4` |
| [backends/gguf.py](src/qbench/backends/gguf.py) | GGUF: pobieranie z Hub, pliki dzielone, **lokalna kwantyzacja** `llama-quantize` (opcjonalnie z imatrix) |
| [backends/gguf_server.py](src/qbench/backends/gguf_server.py) | domyślny silnik GGUF: proces `llama-server` z oficjalnego wydania llama.cpp (wersja b13171) |
| [monitor.py](src/qbench/monitor.py) | próbkowanie VRAM w osobnym wątku (NVML), licznik energii GPU |
| [metrics.py](src/qbench/metrics.py) | accuracy, macro-F1, F1 klasy, macierz pomyłek, odsetek odpowiedzi nieprawidłowych, przedziały bootstrap, test McNemara |
| [analysis.py](src/qbench/analysis.py) | agregacja, front Pareto, istotność względem wariantu referencyjnego (McNemar dla accuracy, sparowany bootstrap dla F1), wykresy, raport |
| [env.py](src/qbench/env.py) | zapis środowiska: wersje pakietów, GPU, sterownik, CUDA, commit git |

## Instalacja (Windows, GPU NVIDIA)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"                       # rdzeń + analiza (bez GPU)

# Backend HF + bitsandbytes
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[hf]"

# Backend GGUF (llama.cpp z CUDA): gotowe koło albo kompilacja
pip install llama-cpp-python --only-binary llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124
#   Biblioteki cudart/cublas są brane z pakietu torch (CUDA Toolkit nie jest potrzebny);
#   backend gguf dopisuje je do PATH automatycznie.
#   Alternatywa: $env:CMAKE_ARGS="-DGGML_CUDA=on"; pip install llama-cpp-python --no-binary llama-cpp-python

# Silnik GGUF i narzędzia kwantyzacji: wydanie llama.cpp b13171 (CUDA 12.4) rozpakowane do tools\llama.cpp
#   (llama-server, llama-quantize, llama-imatrix); reproduce.ps1 pobiera je automatycznie

# Modele z ograniczonym dostępem (Bielik, PLLuM): zaakceptuj warunki na stronie modelu, potem
hf auth login
```

Można też użyć [scripts/reproduce.ps1](scripts/reproduce.ps1), który wykonuje instalację i cały eksperyment.

## Użycie

```powershell
qbench run configs/smoke.yaml                          # test potoku bez GPU i sieci (kilka sekund)
qbench inspect configs/experiment.yaml                 # statystyki zbiorów + podgląd promptu
qbench run configs/experiment.yaml --dry-run           # lista zadań (run/skip)
qbench run configs/experiment.yaml                     # pełny eksperyment + analiza
qbench run configs/experiment.yaml --only "bielik-4.5b.*cbd"   # wybrane zadania
qbench run configs/experiment.yaml --retry-failed      # ponów zadania oom/spilled/error
qbench run configs/experiment.yaml --only=-imx --force # wymuś ponowny pomiar wybranych zadań
qbench analyze results/main                            # tylko analiza
```

Przerwany eksperyment można wznowić tym samym poleceniem. Zadania, których odcisk konfiguracji
się nie zmienił, zostaną pominięte, a każda zmiana parametru unieważnia tylko zadania, których dotyczy.

## Rozszerzanie

**Nowy poziom kwantyzacji**: dopisz go do listy `quants` (np. `IQ3_M`, `Q4_0`).

**Kwantyzacja z macierzą ważności (imatrix)**: dodaj do wariantu z `quantize_from` klucz `imatrix`.
Macierz jest liczona raz przez `llama-imatrix` i trafia do pamięci podręcznej w `models_dir`.
Etykieta wariantu dostaje przyrostek `-imx`.

```yaml
      - backend: gguf
        quants: [Q4_K_M, Q3_K_M, Q2_K, IQ2_M]
        quantize_from: {repo: speakleash/Bielik-4.5B-v3.0-Instruct-GGUF, file: "*fp16.gguf"}
        imatrix:
          calibration: data/calibration_pl_wiki.txt   # python scripts/make_calibration.py
          model: {repo: speakleash/Bielik-4.5B-v3.0-Instruct-GGUF, file: "*Q8_0.gguf"}  # musi zmieścić się w VRAM
          chunks: 200
          ctx: 512
```

Zamiast `calibration` można podać gotowy plik (`imatrix: {path: ...}` lub `{repo, file}`).

**Nowy model**:

```yaml
  - name: gemma-3-4b
    params_b: 4.3
    hf_id: google/gemma-3-4b-it
    variants:
      - {backend: hf, quants: [fp16, nf4]}
      - {backend: gguf, repo: bartowski/google_gemma-3-4b-it-GGUF, file: "*-{quant}.gguf", quants: [Q8_0, Q4_K_M]}
```

**Nowy zbiór danych**: dodaj wpis w `datasets` z `path`, `text_field`, `label_field`, mapą `labels`
oraz `instruction`. Lokalne pliki obsługuje `source: jsonl|csv` z `{split}` w ścieżce.

**Nowy silnik inferencji**: dodaj klasę dziedziczącą po `Backend` (`load`, `generate`) i zarejestruj ją
w [backends/\_\_init\_\_.py](src/qbench/backends/__init__.py).

## Metodyka pomiaru (do rozdziału metodologicznego)

- **Dekodowanie zachłanne** (temperatura 0) i ten sam prompt w postaci wiadomości czatu, do której każdy
  silnik stosuje szablon czatu modelu. Odpowiedź jest mapowana na etykietę parserem odpornym na wielkość
  liter, diakrytyki, formatowanie i bloki `<think>`. Odpowiedź, której nie da się zmapować, liczy się
  jako błąd i jest raportowana osobno (`invalid_rate`).
- **Batch = 1**, czyli scenariusz interaktywny na komputerze osobistym. Najpierw `warmup` niemierzonych
  zapytań. W llama.cpp cache prefiksu KV jest wyłączony (`prefix_cache: false`), żeby porównanie
  z transformers było uczciwe.
- **Izolacja**: każde zadanie działa w nowym procesie, więc pomiar VRAM nie zawiera pozostałości po
  poprzednim modelu, a awaria natywna (np. brak pamięci w llama.cpp) nie przerywa eksperymentu.
- **VRAM**: pod Windows (WDDM) nie da się zmierzyć pamięci pojedynczego procesu, dlatego mierzone jest
  użycie całego urządzenia przez NVML co 20 ms, a od wyniku odejmowana jest wartość bazowa sprzed
  załadowania modelu (`peak_vram_delta_mb`). Dla transformers zapisywane są też szczyty alokatora PyTorch.
  **Przed pomiarami zamknij przeglądarkę i inne aplikacje korzystające z GPU.**
- **Czas**: latencja każdego zapytania (średnia, mediana, p95), przepustowość (przykłady/s, tokeny/s),
  czas ładowania modelu.
- **Energia**: sprzętowy licznik energii GPU (NVML, Volta i nowsze), w przeliczeniu na przykład.
- **Brak pamięci to wynik**: wariant, który się nie mieści, dostaje status `oom` albo `spilled` i trafia
  do raportu. Pod Windows sterownik zamiast błędu po cichu przelewa pamięć do RAM, dlatego `worker.py`
  wykrywa to na podstawie szczytu VRAM urządzenia (oba silniki) i rezerwacji alokatora PyTorch
  (transformers). Odciążanie na CPU jest wyłączone (`allow_cpu_offload: false`).
- **Statystyka**: 95% przedziały ufności metodą bootstrap (1000 prób). Każdy wariant jest porównywany
  z referencją tego samego modelu: dokładny test McNemara dla accuracy (PolEmo2.0-IN) i sparowany bootstrap
  różnicy F1 (10 000 prób) dla F1 klasy szkodliwej (CBD). Korekta Holma obejmuje wszystkie modele w danej
  parze (zbiór, tryb).
- **Klasyfikator trywialny**: dla każdej pary (zbiór, tryb) liczony jest najlepszy wynik stałej odpowiedzi.
  Na front Pareto trafiają tylko konfiguracje, których dolna granica 95% CI go przekracza
  (`above_trivial` w `results.csv`).
- **Przygotowanie modelu GGUF** (pobieranie, kwantyzacja, imatrix) odbywa się w `Backend.prepare()` przed
  pomiarem wartości bazowej, więc nie wlicza się do szczytu VRAM ani do czasu ładowania.
- **Efektywne bity na parametr**: rozmiar modelu (plik GGUF lub `get_memory_footprint()`) × 8 / liczba
  parametrów. Pozwala to porównywać formaty GGUF i bitsandbytes na jednej osi.

## Struktura wyników

```
results/main/            (tak samo results/prompt_sens/ i results/control_qwen/)
  meta/config.yaml, env.json, jobs.yaml
  runs/<job_id>/job.json, summary.json, predictions.jsonl, worker.log
  analysis/results.csv, significance.csv, pareto_*.csv, fig_*.png|pdf, report.md
```
