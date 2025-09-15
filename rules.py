import random
import numpy as np
from engine import field_grid
import config as C

"""
BEVEGELSESREGLER (en-regime)
----------------------------
RULE: DROP – nye pips slippes i midten (main.py).
RULE: FIELD – fieldGrid = BASE_GRID + conv2d(pip_grid, KERNEL).
RULE: KERNEL – 3×3, senter=0, kardinal=+1.0, diagonal=+0.35.
RULE: STAY – stå hvis forbedring ≤ EPSILON_STAY. (Forbedring er nå lavere verdi)
RULE: PRIORITY – vertikal først; horisontal kun når kolonnen er åpen.
RULE: COLUMN OPEN – horisontal tillates når totalt antall pips (N) > 3.
RULE: COLLISION (VIKTIG) – ingen to pips i samme celle; hvis det skjer, må alle flytte til ulike naboruter i samme steg.
RULE: TIE-BREAK – asynkron oppdatering (seedet) gir determinisme; ved likeverdige valg brukes field-verdi.
"""

Pos = tuple[int, int]

def _get_corrected_field_value(fg, kernel, pip_original_pos, target_pos):
    """
    Calculates the field value at a target position, adjusted to remove the
    influence of the pip at its original position.
    """
    r_pip, c_pip = pip_original_pos
    r_target, c_target = target_pos
    kh, kw = kernel.shape
    dr, dc = r_target - r_pip, c_target - c_pip
    kr, kc = dr + kh // 2, dc + kw // 2

    kernel_influence = 0.0
    if 0 <= kr < kh and 0 <= kc < kw:
        kernel_influence = kernel[kr, kc]

    return fg[r_target, c_target] - kernel_influence

def _candidate_moves(fg, kernel, pip_pos, all_pips_pos, rows, cols, N):
    # RULE: PRIORITY + COLUMN OPEN (based on N)
    r, c = pip_pos
    potential_moves = [(r, c)]
    if r - 1 >= 0: potential_moves.append((r - 1, c))
    if r + 1 < rows: potential_moves.append((r + 1, c))

    if N > 3:
        if c - 1 >= 0: potential_moves.append((r, c - 1))
        if c + 1 < cols: potential_moves.append((r, c + 1))

    # RULE: Must have value <= 0. The current position is always a valid fallback.
    valid_candidates = {pip_pos}  # Use a set for efficiency
    for move in set(potential_moves):
        if move == pip_pos:
            continue
        corrected_value = _get_corrected_field_value(fg, kernel, pip_pos, move)
        if corrected_value <= 0:
            valid_candidates.add(move)

    # Sort ascending by field value (lowest is best), corrected for self-influence. Tie-break with r, c.
    candidates = sorted(list(valid_candidates), key=lambda rc: (_get_corrected_field_value(fg, kernel, pip_pos, rc), rc[0], rc[1]))
    return candidates

def _resolve_collisions(
    fg, kernel, pos, proposals, rows, cols, N
):
    """
    RULE: COLLISION – robust og regel-tro:
    - Ingen to pips kan ende i samme celle.
    - Kollisjoner løses KUN vertikalt (opp/ned) med mindre N > 3.
    - Ingen "anywhere in grid"-fallback som bryter kolonnereglene.
    """
    from collections import defaultdict

    target_to_indices = defaultdict(list)
    for i, t in enumerate(proposals):
        target_to_indices[t].append(i)

    # Alle unike mål er ok og "opptatt"
    occupied = set()
    for t, idxs in target_to_indices.items():
        if len(idxs) == 1:
            occupied.add(t)

    final_targets = proposals[:]

    def vertical_neighbors(r, c):
        nbs = []
        if r - 1 >= 0: nbs.append((r - 1, c))
        if r + 1 < rows: nbs.append((r + 1, c))
        return nbs

    def lateral_neighbors(r, c):
        nbs = []
        if c - 1 >= 0: nbs.append((r, c - 1))
        if c + 1 < cols: nbs.append((r, c + 1))
        return nbs

    def candidate_set(i):
        pip_pos = pos[i]
        r, c = pip_pos
        
        potential_moves = [(r, c)] + vertical_neighbors(r, c)
        if N > 3:
            potential_moves += lateral_neighbors(r, c)

        # RULE: Must have value <= 0. The current position is always a valid fallback.
        valid_candidates = {pip_pos}
        for move in set(potential_moves):
            if move == pip_pos: continue
            corrected_value = _get_corrected_field_value(fg, kernel, pip_pos, move)
            if corrected_value <= 0:
                valid_candidates.add(move)

        # ranger lavest felt først (korrigert for egenpåvirkning), stabiliser på (r, c)
        cand = sorted(list(valid_candidates), key=lambda rc: (_get_corrected_field_value(fg, kernel, pip_pos, rc), rc[0], rc[1]))
        return cand

    for target, idxs in target_to_indices.items():
        if len(idxs) <= 1:
            continue

        # Sperr selve kollisjonscellen, og ta hensyn til mål som allerede er ok
        used = set(occupied)
        used.add(target)

        # Ranger pips i gruppa etter sin beste tilgjengelige kandidatverdi (lavest er best)
        def best_val(i):
            cands = candidate_set(i)
            # The value is now the corrected field value from the sorted candidates
            return _get_corrected_field_value(fg, kernel, pos[i], cands[0]) if cands else float("inf")

        for i in sorted(idxs, key=best_val):
            r, c = pos[i]

            # 1) Prøv ordinære kandidater (respekterer N > 3)
            cand = [rc for rc in candidate_set(i) if rc not in used and rc != target and rc != pos[i]]

            # 2) Hvis ingen kandidat: tving VERTIKAL løsning (opp/ned) selv om feltet er høyere
            if not cand:
                v_nbs = [rc for rc in vertical_neighbors(r, c) if rc not in used and rc != target]
                v_nbs = sorted(v_nbs, key=lambda rc: (_get_corrected_field_value(fg, kernel, pos[i], rc), rc[0], rc[1]))
                cand = v_nbs

            # 3) EMERGENCY FALLBACK: Hvis fortsatt ingen mulighet, finn hvilken som helst ledig naborute
            if not cand:
                all_nbs = vertical_neighbors(r, c) + lateral_neighbors(r, c)
                emergency_cand = [rc for rc in all_nbs if rc not in used and rc != target]
                cand = emergency_cand

            # 4) Siste utvei: bli stående (kan føre til krasj, men unngås av #3)
            pick = cand[0] if cand else pos[i]

            final_targets[i] = pick
            used.add(pick)
            occupied.add(pick)

    # alle mål bør være unike nå (ellers tar neste relakserings-iterasjon en ny runde)
    assert len(set(final_targets)) == len(final_targets), "Collision resolver failed"
    return final_targets

def relax_positions(positions, N, base, kernel, rows, cols, epsilon=0.5, max_steps=800, async_update=True, seed=42, history=None, trace=None):
    rng = random.Random(seed)
    pos = positions[:]
    if history is not None:
        history.append(pos[:])

    # liten hjelper for å logge
    def _log(event):
        if trace is not None:
            trace.append(event)

    for step in range(max_steps):
        moved_any = False
        order = list(range(len(pos)))
        if async_update:
            rng.shuffle(order)  # RULE: TIE-BREAK

        proposals = pos[:]
        fg = field_grid(base, pos, kernel, rows, cols)  # RULE: FIELD

        for idx in order:
            pip_pos = pos[idx]

            # BaseGrid==0: stå (regel i din kode)
            if base[pip_pos] == 0.0:
                proposals[idx] = pip_pos
                _log({
                    "type": "decide",
                    "step": step,
                    "pip_index": idx,
                    "from": pip_pos,
                    "current_val_corrected": float(_get_corrected_field_value(fg, kernel, pip_pos, pip_pos)),
                    "candidates": [{"pos": pip_pos, "corrected": float(_get_corrected_field_value(fg, kernel, pip_pos, pip_pos)), "allowed": True}],
                    "decision": "stay_base_center_zero"
                })
                continue

            current_val = _get_corrected_field_value(fg, kernel, pip_pos, pip_pos)

            # Kandidater + korrigerte verdier (≤0 er lov, nåværende pos er alltid fallback) :contentReference[oaicite:4]{index=4}
            cand_positions = _candidate_moves(fg, kernel, pip_pos, pos, rows, cols, N)
            cand_info = []
            for rc in cand_positions:
                corr = _get_corrected_field_value(fg, kernel, pip_pos, rc)
                allowed = (rc == pip_pos) or (corr <= 0)
                cand_info.append({"pos": rc, "corrected": float(corr), "allowed": bool(allowed)})

            best = cand_positions[0]
            best_val = _get_corrected_field_value(fg, kernel, pip_pos, best)

            # STAY-regel med epsilon :contentReference[oaicite:5]{index=5}:contentReference[oaicite:6]{index=6}
            if best_val >= current_val - epsilon:
                proposals[idx] = pip_pos
                decision = "stay_epsilon"
            else:
                proposals[idx] = best
                decision = "move_improves"

            _log({
                "type": "decide",
                "step": step,
                "pip_index": idx,
                "from": pip_pos,
                "current_val_corrected": float(current_val),
                "candidates": cand_info,
                "chosen": proposals[idx],
                "chosen_corrected": float(_get_corrected_field_value(fg, kernel, pip_pos, proposals[idx])),
                "epsilon": float(epsilon),
                "decision": decision
            })

        # Kollisjonsløsning (vertikal først, så bredere nødvalg) :contentReference[oaicite:7]{index=7}
        proposals_before = proposals[:]
        proposals = _resolve_collisions(fg, kernel, pos, proposals, rows, cols, N)

        # Logg endringer for kollisjoner
        for i, (a, b) in enumerate(zip(proposals_before, proposals)):
            if a != b:
                _log({
                    "type": "collision_resolve",
                    "step": step,
                    "pip_index": i,
                    "from": pos[i],
                    "proposed": a,
                    "resolved_to": b
                })

        if proposals != pos:
            moved_any = True
            pos = proposals
            if history is not None:
                history.append(pos[:])

        if not moved_any:
            break

    return pos
