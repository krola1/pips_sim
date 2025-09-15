# PIPS-SIM (modular)

Dette er et modulært oppsett av simuleringen, nå med tydelig markerte regler i `rules.py`.

## Viktige regler (kort)
- **DROP:** Slipp i midten (b4/index 10).
- **FIELD:** base + konvolusjon av pip‑grid med kjerne.
- **KERNEL:** 3×3, senter=0; kardinal=1.0; diagonal=0.35.
- **STAY:** stå hvis forbedring ≤ epsilon.
- **PRIORITY:** vertikal først; horisontal kun når kolonnen er «åpen».
- **COLUMN OPEN:** terskel = `COLUMN_OPEN_THRESHOLD` (toggle via `ALLOW_HORIZONTAL`).
- **COLLISION (VIKTIG):** ingen to pips i samme celle; ved konflikt må de ut til ulike naboruter i samme steg.

Se `rules.py` for detaljer; hver regel er merket med `RULE:`.

## Rask start
```bash
pip install -r requirements.txt
python main.py --N 4
python main.py --allow-horiz
```
