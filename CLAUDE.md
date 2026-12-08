# Leaf Doctor – working rules

Solo project (one contributor). Plant disease web app: PyTorch model + FastAPI + plain HTML/CSS.
Merges ponytail (smallest complete change) with the four Karpathy guidelines (multica-ai/andrej-karpathy-skills, MIT-style plain-text rules).
Bias: caution over speed on anything that touches the model or its reported accuracy; speed on trivial edits.

## 1. Think first
- State assumptions. If unclear or several readings exist, ask or list them; do not pick silently.
- If a simpler approach exists, say so and push back.

## 2. Smallest complete change (ponytail)
- Take the first option that fully works: skip it, reuse what exists, stdlib/platform, installed dependency, one line, then minimum code.
- No feature, option, abstraction or error handling nobody asked for. Name what you skipped in one line.
- Never cut: input validation at upload/API boundaries, security, accessibility, anything requested.
- New non-trivial logic gets one small check (assert or test). Shortcuts with a limit get `shortcut: <limit>, <when to upgrade>`.

## 3. Surgical edits
- Every changed line traces to the request. No drive-by refactors or restyling.
- Remove only the imports/files your own change orphaned. Mention other dead code, do not delete it.
- Bug fix: grep every caller first, fix the root cause once.

## 4. Verify against a goal
- Turn the task into a check, then run it. "Done" means the check passed, not "looks right".
- Plan multi-step work as `step -> verify: check`.
- Report what was not checked and any risk, in one or two lines.

## Project facts
- Run server: `.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000` (serves `web/` and `POST /predict`).
- Train: `.venv\Scripts\python.exe train.py --data PlantVillage-Dataset/raw/color --epochs 8` -> `model/` (weights, `classes.json`, `report.json`).
- UI follows `DESIGN.md` (Apple-style tokens, Inter/system fonts, one blue accent). Never use Apple's name, logos or fonts files.
- Treatment text lives in `app/advice.json`; it is general guidance, not expert agronomy. Keep the disclaimer in the page.

## Project guardrails
- Do not quote accuracy from `report.json` as real-world accuracy: the split is random per image and PlantVillage is lab photos. Only a held-out or field-photo (PlantDoc) test counts.
- Never commit the dataset or `model/*.pt` (see `.gitignore`).
- Do not install or run third-party skills/packages without the user running or approving it. Scan results from skills.sh are a reason to stop.
- Replies to the user: action first, short numbered steps (i-have-adhd).
