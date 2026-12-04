# Raport de acceptare pe faze

Stare la 2026-10-13. Nu se declară succes pentru calitatea modelului doar pe baza unui smoke test.

## Format cerut

`PHASE: STATUS: FILES CHANGED: COMMANDS EXECUTED: TESTS: RESULTS: KNOWN LIMITATIONS: NEXT PHASE:`

## Faza 1 — implementarea proiectului

- PHASE: implementare inițială și testare locală
- STATUS: PASS
- FILES CHANGED: `pyproject.toml`, `requirements.txt`, `.gitignore`, `gpt_project/{__init__,model,tokenizer,data,checkpoint,train,cli}.py`, `tests/{test_model,test_data,test_checkpoint,test_training}.py`, `README.md`, `ACCEPTANCE.md`
- COMMANDS EXECUTED: `python3.11 -m venv .venv`; `.venv/bin/python -m pip install --upgrade pip`; `.venv/bin/python -m pip install -e '.[dev]'`; `.venv/bin/python -m gpt_project.cli env-check`; `.venv/bin/pytest`; `.venv/bin/python -m compileall -q gpt_project tests`; `.venv/bin/python -m gpt_project.cli build-model --size gpt50m`
- TESTS: pytest — 10 passed; compileall — success
- RESULTS: Python 3.11.10, PyTorch 2.14.1, macOS ARM64, MPS disponibil și ales automat. GPT-50M construit: 50,832,384 parametri. Sistemul avea inițial doar Python 3.9.6 fără PyTorch; venv-ul valid a fost creat cu Homebrew Python 3.11.10.
- KNOWN LIMITATIONS: această fază verifică implementarea/testele, nu viteza sau convergența pe corpus mare.
- NEXT PHASE: data pipeline real, MPS smoke train, validare, resume, generare și TensorBoard.

## Faza 2 — date Wikipedia și smoke training local pe M4

- PHASE: integrare end-to-end
- STATUS: PASS pentru funcționalitatea smoke; nu afirmă calitatea unui model conversațional/util
- FILES CHANGED: `gpt_project/data.py`, `gpt_project/cli.py`, `gpt_project/checkpoint.py`, `README.md`, `ACCEPTANCE.md`; artefactele locale sunt ignorate de git
- COMMANDS EXECUTED: `fetch-wikipedia-corpus` cu patru titluri; `prepare-data` cu validation fraction 0.25; tiny train 3 pași pe MPS; validate; generate; resume 2 pași; parse TensorBoard events; GPT-50M train un pas pe MPS cu batch 1; GPT-50M validate și generate; pytest final.
- TESTS: smoke Tiny și GPT-50M încheiate; resume de la step 3 la step 5; validation/generation returnate; TensorBoard scalar tags citite; pytest — 10 passed.
- RESULTS: Wikipedia REST a furnizat 4 rezumate; împărțire document-level 3/1, cu 1776/518 tokeni byte. Tiny MPS: train loss 5.0893, validation loss 5.0923 la step 3. GPT-50M MPS: un pas de training batch 1, validation loss 4.2493. TensorBoard tags: `loss/train`, `loss/validation`, `loss/train_step`. O eroare inițială de restaurare MPS RNG (tip ByteTensor) a fost corectată și resume rerulat cu succes.
- KNOWN LIMITATIONS: corpusul este foarte mic, doar rezumate; 1 pas GPT-50M confirmă execuția locală, nu antrenare susținută sau convergență. Generarea byte-level poate produce secvențe UTF-8 invalide, afișate în siguranță cu replacement glyph.
- NEXT PHASE: rafinări doar cu benchmark și corpus adecvat; altfel implementarea minimă este gata pentru experimente.

## Criterii finale

| # | Criteriu | Status verificat |
|---:|---|---|
| 1 | environment check trece | PASS — Python 3.11.10, torch 2.14.1, MPS true |
| 2 | modelul trece forward test | PASS — shape corect și loss finit |
| 3 | causal mask este verificat | PASS — triunghiular inferior și invarianta logits față de tokenii viitori |
| 4 | tiny overfit test trece | PASS — loss scade sub 20% din valoarea inițială |
| 5 | tokenizerul funcționează | PASS — UTF-8 roundtrip |
| 6 | Wikipedia preprocessing funcționează | PASS — markup test și 4 documente REST preparate |
| 7 | split-ul nu are leakage | PASS — split document-level, hashes disjuncte în manifest |
| 8 | tokenizarea funcționează | PASS — tokenizer și dataset prep verificate |
| 9 | dataset loader-ul funcționează | PASS — batch shape și shift next-token testate |
| 10 | smoke test-ul trece | PASS — tiny + un pas GPT-50M; smoke, nu convergență |
| 11 | checkpoint save/load funcționează | PASS — roundtrip greutăți și optimizer |
| 12 | resume training funcționează | PASS — test automat și resume MPS până la step 5 |
| 13 | modelul 50M poate fi construit | PASS — 50,832,384 parametri |
| 14 | modelul 50M poate executa training local pe M4 | PASS — un pas MPS, batch 1, Mac M4 16 GB; durată lungă nevalidată |
| 15 | validation poate fi executată | PASS — tiny și GPT-50M pe MPS |
| 16 | generation funcționează | PASS — ieșire obținută; byte-sampling poate produce replacement glyph |
| 17 | TensorBoard logging funcționează | PASS — event tags citite cu EventAccumulator |
| 18 | README-ul conține instrucțiuni complete | PASS — instalare, date, antrenare, resume, validare, generare, logging, limitări |
| 19 | toate testele automate trec | PASS — 10 passed |
| 20 | fără pretrained weights/tokenizer în pipeline-ul real | PASS — byte tokenizer determinist, random init, fără download-uri pretrained |

## Faza 3 — Local GPT Lab web UI

- PHASE: interfață locală pentru configurare, fișiere, teste și inferență
- STATUS: PASS pentru smoke web/API; suitea de bază PASS
- FILES CHANGED: `web/server.py`, `web/index.html`, `web/styles.css`, `web/app.js`, `gpt_project/cli.py`, `README.md`, `ACCEPTANCE.md`
- COMMANDS EXECUTED: design-system și UI stack guideline search; `node --check web/app.js`; `python3` AST parse server; `.venv/bin/python -m pytest`; `curl /api/status`; `curl /api/files?path=data/processed`; `curl /api/manifest`; `curl -X POST /api/test` și `curl /api/jobs/<id>`
- TESTS: pytest — 10 passed; API test job model group — passed (4 tests); JavaScript syntax — pass; Python server AST syntax — pass
- RESULTS: dashboard served HTML locally; environment API reports MPS; file listing & manifest returned; async test endpoint completed with status passed. Local server is running at http://127.0.0.1:8765.
- KNOWN LIMITATIONS: local single-user UI, procesele lungi rulează într-un server thread local; fonturile web sunt opționale și au fallback local
- NEXT PHASE: execută suitea, testează endpoint-urile și pornește serverul local pentru confirmarea endpoint-ului

## Faza 4 — vizibilitate progres/throughput pentru MPS

- PHASE: observabilitate în timpul antrenării
- STATUS: PASS pentru raportarea progresului și step-time; utilizarea procentuală GPU rămâne limitare platformei
- FILES CHANGED: `gpt_project/train.py`, `web/server.py`, `web/app.js`, `web/index.html`, `web/styles.css`, `README.md`, `ACCEPTANCE.md`
- COMMANDS EXECUTED: `pytest`; tiny training MPS 3 steps; POST `/api/train` tiny 4-step MPS job; GET `/api/jobs/<id>`; `node --check`; `compileall`
- TESTS: 10 passed; web training job status passed; test-group endpoint passed
- RESULTS: logs now report step/total, train and validation losses, elapsed seconds, measured per-step time and estimated remaining time; UI tracks those metrics. MPS synchronization is used around timed train steps.
- KNOWN LIMITATIONS: PyTorch MPS does not expose portable GPU utilization percent. Use Activity Monitor > Window > GPU History or GPU tab to inspect device activity. Max utilization is neither promised nor a correctness criterion.
- NEXT PHASE: open the running dashboard, launch an actual longer job, and observe Activity Monitor in parallel for workload-specific measurement.

## Faza 5 — preset local Small Language Model

- PHASE: adăugare preset compact în CLI și web UI
- STATUS: PASS
- FILES CHANGED: `gpt_project/model.py`, `gpt_project/cli.py`, `web/server.py`, `web/index.html`, `web/app.js`, `README.md`, `tests/test_model.py`, `ACCEPTANCE.md`
- COMMANDS EXECUTED: `.venv/bin/python -m gpt_project.cli build-model --size tiny`; `... --size small`; pytest; `curl /api/model-info?size=small`; POST `/api/train` one-step small MPS; GET job
- TESTS: 11 passed; model-info returned 858,880 parameters; one-step UI train job passed on MPS
- RESULTS: `small` choice enabled in CLI/UI; tested training step and checkpoint creation on MPS
- KNOWN LIMITATIONS: modelul mic tot necesită corpus adecvat; parametr count nu promite performanță lingvistică
- NEXT PHASE: rulează testele și verifică model-info endpoint

## Faza 6 — cale output training din web UI

- PHASE: corectarea rezolvării căilor pentru procese CLI pornite din web
- STATUS: PASS
- FILES CHANGED: `web/server.py`, `ACCEPTANCE.md`
- COMMANDS EXECUTED: POST `/api/train` cu `output_dir=artifacts/ui-path-smoke`; GET job; verificare `ls` output/checkpoint și TensorBoard; pytest
- TESTS: web training job passed; `artifacts/ui-path-smoke/latest.pt` și `runs/ui-path-smoke/events...` existente; 11 passed
- RESULTS: web backend transmite acum căi relative la root proiectului pentru date/checkpoint/logs (fără spații absolute care erau interpretate față de workspace greșit de CLI)
- KNOWN LIMITATIONS: serverul web care rula deja trebuie repornit pentru a încărca acest fix; joburile pornite anterior nu au produs artefact în directorul declarat. Pentru alegerea `tiny`, output este directorul din câmpul Checkpoint directory (implicit `artifacts/web-run`), nu `artifacts/small-run`.
- NEXT PHASE: utilizatorul repornește dashboard-ul și confirmă noua rulare prin lista de fișiere/checkpoint.
