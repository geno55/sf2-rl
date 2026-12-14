"""4-Table Behavior Runner directly on real SNES ROM (`snes9x_libretro.dll`) + real-ROM `.sf2replay` exporter."""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from reference.rom_env import JOY_LEGAL_COMBAT_MASK, PyActionToJoypad, extract_obs_from_wram
from reference.snes_oracle import SnesOracle
from training.policy import load_policy_runner
from training.sf2_env import ACTION_NAMES, CHAR_NAMES, EXPECTED_OBS_SCHEMA_HASH, NUM_ACTIONS


def _clamp_hp(raw: int) -> int:
    return 0 if raw >= 0xB1 else raw


def _bcd(v: int) -> int:
    return ((v >> 4) & 0xF) * 10 + (v & 0xF)


def _eval_opp_behavior(args_t: tuple[str, int, list[int], bool]) -> dict[str, Any]:
    ckpt_path, opp_id, jitters, export_replay = args_t
    runner = load_policy_runner(ckpt_path, device="cpu", deterministic=True)
    st_path = PROJECT_ROOT / ".game_data" / "oracle_states" / f"opp_{opp_id:02d}_diff7.state"

    act_counts = np.zeros((NUM_ACTIONS,), dtype=np.int64)
    illegal_acts = 0
    total_steps = 0
    wins = 0
    rounds_won = 0
    rounds_lost = 0
    dmg_dealt = 0
    dmg_taken = 0
    blocks = 0
    specials = 0
    throws = 0
    dizzies_inf = 0
    dizzies_suf = 0
    replay_obj: dict[str, Any] | None = None

    with SnesOracle(render_video=False) as o:
        for ep_idx, jit in enumerate(jitters):
            o.load_state(st_path)
            if jit > 0:
                o.step(0, frames=jit)
            q = PyActionToJoypad()
            prev_pos = None
            runner.reset_hidden()
            hp1_p = _clamp_hp(o.u8(0x7E0C2B))
            hp2_p = _clamp_hp(o.u8(0x7E0E2B))
            st1_p = o.u8(0x7E0C03)
            st2_p = o.u8(0x7E0E03)
            diz1_p = o.u8(0x7E0C89)
            diz2_p = o.u8(0x7E0E89)
            r1_p, r2_p = o.u8(0x7E0CD0), o.u8(0x7E0ED0)

            rec = export_replay and (ep_idx == 0)
            frames_rec: list[dict[str, Any]] = []
            events_rec: list[dict[str, Any]] = []
            f_idx = 0

            for _ in range(7500):
                if o.u8(0x7E0CD0) >= 2 or o.u8(0x7E0ED0) >= 2 or o.u8(0x7E00C4) in (0x06, 0x08, 0x0A) or o.u8(0x7E1A78) != 0:
                    break
                c4, c5 = o.u8(0x7E00C4), o.u8(0x7E00C5)
                if c4 == 0x04 and c5 == 0x0A and o.u8(0x7E1ACF) == 0 and o.u8(0x7E1A63) == 0:
                    st1 = o.u8(0x7E0C03)
                    facing = 1 if (o.u8(0x7E0C14) & 0x40) != 0 else -1
                    if q.remaining > 0 and (st1 in (0x0E, 0x14) or o.u8(0x7E0C89) != 0 or facing != q.locked_facing):
                        q.abort()
                    obs, mask, prev_pos = extract_obs_from_wram(o.wram, q.remaining, prev_pos)
                    act = int(runner(obs, mask))
                    if ((mask >> act) & 1) == 0:
                        illegal_acts += 1
                    act_counts[act] += 1
                    total_steps += 1
                    for j in q.step_frames(act, facing, 2):
                        o.step(j & JOY_LEGAL_COMBAT_MASK, frames=1)

                    hp1 = _clamp_hp(o.u8(0x7E0C2B))
                    hp2 = _clamp_hp(o.u8(0x7E0E2B))
                    st1_n = o.u8(0x7E0C03)
                    st2_n = o.u8(0x7E0E03)
                    diz1_n = o.u8(0x7E0C89)
                    diz2_n = o.u8(0x7E0E89)
                    dd = max(0, hp2_p - hp2)
                    dt = max(0, hp1_p - hp1)
                    dmg_dealt += dd
                    dmg_taken += dt
                    if st1_n == 0x08 and st1_p != 0x08:
                        blocks += 1
                    if st1_n == 0x0C and st1_p != 0x0C:
                        specials += 1
                    if st2_n == 0x14 and st2_p != 0x14:
                        throws += 1
                    if diz2_n != 0 and diz2_p == 0:
                        dizzies_inf += 1
                    if diz1_n != 0 and diz1_p == 0:
                        dizzies_suf += 1

                    if rec:
                        x1 = o.u8(0x7E0C07) | (o.u8(0x7E0C08) << 8)
                        y1 = o.u8(0x7E0C0A) | (o.u8(0x7E0C0B) << 8)
                        x2 = o.u8(0x7E0E07) | (o.u8(0x7E0E08) << 8)
                        y2 = o.u8(0x7E0E0A) | (o.u8(0x7E0E0B) << 8)
                        f1 = 1 if (o.u8(0x7E0C14) & 0x40) != 0 else -1
                        f2 = 1 if (o.u8(0x7E0E14) & 0x40) != 0 else -1
                        cam_x = o.u8(0x7E19E7) | (o.u8(0x7E19E8) << 8)
                        projs = []
                        if o.u8(0x7E1000) != 0 and o.u8(0x7E102B) < 0xFE and o.u8(0x7E103E) != 0:
                            px = o.u8(0x7E1007) | (o.u8(0x7E1008) << 8)
                            py = o.u8(0x7E100A) | (o.u8(0x7E100B) << 8)
                            projs.append({"owner": 0, "x": px, "y": py, "facing": f1, "kind": 0, "live": True})
                        if o.u8(0x7E1050) != 0 and o.u8(0x7E107B) < 0xFE and o.u8(0x7E108E) != 0:
                            px = o.u8(0x7E1057) | (o.u8(0x7E1058) << 8)
                            py = o.u8(0x7E105A) | (o.u8(0x7E105B) << 8)
                            projs.append({"owner": 1, "x": px, "y": py, "facing": f2, "kind": 1, "live": True})
                        if dd > 0:
                            events_rec.append({"frame": f_idx, "kind": "hit", "actor": 0, "move": str(act), "dmg": dd})
                        if dt > 0:
                            events_rec.append({"frame": f_idx, "kind": "hit", "actor": 1, "move": "cpu", "dmg": dt})
                        frames_rec.append({
                            "f": f_idx,
                            "timer": _bcd(o.u8(0x7E1AC8)),
                            "cam_x": cam_x,
                            "hitstop": o.u8(0x7E0C56),
                            "p1": {
                                "cid": 0, "x": x1, "y": y1, "facing": f1, "hp": hp1,
                                "stun": o.u8(0x7E0C53), "dizzy": 1 if diz1_n else 0,
                                "state": st1_n, "move": o.u8(0x7E0C49), "rounds": o.u8(0x7E0CD0),
                                "atk_box": [x1 + (14 if f1 > 0 else -50), y1 - 66, 36, 36] if o.u8(0x7E0C3E) else None,
                                "hurt_box": [x1 - 18, y1 - (50 if o.u8(0x7E0C44) else 78), 36, 50 if o.u8(0x7E0C44) else 78],
                                "push_box": [x1 - 10, y1 - 66, 20, 66],
                            },
                            "p2": {
                                "cid": opp_id, "x": x2, "y": y2, "facing": f2, "hp": hp2,
                                "stun": o.u8(0x7E0E53), "dizzy": 1 if diz2_n else 0,
                                "state": st2_n, "move": o.u8(0x7E0E49), "rounds": o.u8(0x7E0ED0),
                                "atk_box": [x2 + (14 if f2 > 0 else -50), y2 - 66, 36, 36] if o.u8(0x7E0E3E) else None,
                                "hurt_box": [x2 - 20, y2 - 84, 40, 84],
                                "push_box": [x2 - 12, y2 - 66, 24, 66],
                            },
                            "projs": projs,
                            "rl": {"action": act, "reward": round((dd - dt) / 176.0, 4)},
                        })
                        f_idx += 1

                    hp1_p, hp2_p = hp1, hp2
                    st1_p, st2_p = st1_n, st2_n
                    diz1_p, diz2_p = diz1_n, diz2_n
                else:
                    q.abort()
                    prev_pos = None
                    o.step(0, frames=2)
                    r1_n, r2_n = o.u8(0x7E0CD0), o.u8(0x7E0ED0)
                    if rec and (r1_n != r1_p or r2_n != r2_p):
                        events_rec.append({"frame": max(0, f_idx - 1), "kind": "round_end", "actor": 0 if r1_n > r1_p else 1, "move": "ko", "dmg": 0})
                    r1_p, r2_p = r1_n, r2_n
                    hp1_p = _clamp_hp(o.u8(0x7E0C2B))
                    hp2_p = _clamp_hp(o.u8(0x7E0E2B))

            p1r, p2r = o.u8(0x7E0CD0), o.u8(0x7E0ED0)
            won = (p1r >= 2) or (o.u8(0x7E1A78) != 0) or (o.u8(0x7E00C4) == 0x06)
            if won:
                wins += 1
            rounds_won += p1r
            rounds_lost += p2r
            if rec:
                replay_obj = {
                    "meta": {
                        "seed": jit,
                        "opponent_id": opp_id,
                        "opponent_name": CHAR_NAMES[opp_id],
                        "difficulty": 7,
                        "outcome": "p1_win" if won else "p2_win",
                        "policy_label": f"Ryu SOTA (95/100) vs {CHAR_NAMES[opp_id]} [Real SNES ROM]",
                        "engine_git_sha": "snes9x-real-rom",
                        "obs_schema_hash": f"{EXPECTED_OBS_SCHEMA_HASH:#x}",
                        "total_frames": len(frames_rec),
                    },
                    "events": events_rec,
                    "frames": frames_rec,
                }

    n = len(jitters)
    return {
        "opp_id": opp_id,
        "name": CHAR_NAMES[opp_id],
        "wins": wins,
        "matches": n,
        "win_rate": round(wins / max(n, 1), 4),
        "rounds_won": rounds_won,
        "rounds_lost": rounds_lost,
        "avg_dmg_dealt": round(dmg_dealt / max(n, 1), 1),
        "avg_dmg_taken": round(dmg_taken / max(n, 1), 1),
        "avg_blocks": round(blocks / max(n, 1), 2),
        "avg_specials": round(specials / max(n, 1), 2),
        "avg_throws": round(throws / max(n, 1), 2),
        "avg_dizzies_inf": round(dizzies_inf / max(n, 1), 2),
        "avg_dizzies_suf": round(dizzies_suf / max(n, 1), 2),
        "act_counts": act_counts.tolist(),
        "illegal_acts": illegal_acts,
        "total_steps": total_steps,
        "replay_obj": replay_obj,
    }


def main() -> None:
    ckpt = str(PROJECT_ROOT / "runs" / "sf2_routed_sota" / "best.pt")
    jitters = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27]
    jobs = [(ckpt, oid, jitters, oid in (8, 9)) for oid in range(1, 12)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=11) as ex:
        rows = list(ex.map(_eval_opp_behavior, jobs))

    for r in rows:
        rep = r.pop("replay_obj", None)
        if rep is not None:
            cname = r["name"].lower().replace(".", "").replace("-", "")
            out_rep = PROJECT_ROOT / "replays" / f"ryu_vs_{cname}_realrom_sota.sf2replay"
            out_rep.write_text(json.dumps(rep), encoding="utf-8")
            print(f"Exported real-ROM replay -> {out_rep} ({rep['meta']['total_frames']} frames, outcome={rep['meta']['outcome']})")

    total_act = np.sum([np.array(r["act_counts"], dtype=np.int64) for r in rows], axis=0)
    tot_steps = int(sum(r["total_steps"] for r in rows))
    tot_illegal = int(sum(r["illegal_acts"] for r in rows))
    total_wins = sum(r["wins"] for r in rows)
    total_matches = sum(r["matches"] for r in rows)
    boss4_wins = sum(r["wins"] for r in rows if r["opp_id"] >= 8)
    boss4_matches = sum(r["matches"] for r in rows if r["opp_id"] >= 8)

    act_pcts = sorted(
        [(ACTION_NAMES[i], round(100.0 * total_act[i] / max(tot_steps, 1), 2)) for i in range(NUM_ACTIONS)],
        key=lambda x: -x[1],
    )
    active_verbs = [name for name, pct in act_pcts if pct > 0.05]

    report = {
        "source": "real_snes_rom_snes9x",
        "ckpt": ckpt,
        "obs_schema_hash": f"{EXPECTED_OBS_SCHEMA_HASH:#x}",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "table1_health": {
            "action_ok_pct": round(100.0 * (1.0 - tot_illegal / max(tot_steps, 1)), 4),
            "illegal_actions": tot_illegal,
            "total_steps": tot_steps,
            "takeover_rate": 0.0,
            "episodes": total_matches,
            "overall_wr": round(total_wins / max(total_matches, 1), 4),
            "boss4_wr": round(boss4_wins / max(boss4_matches, 1), 4),
        },
        "table2_combat": {
            "avg_dmg_dealt": round(float(np.mean([r["avg_dmg_dealt"] for r in rows])), 1),
            "avg_dmg_taken": round(float(np.mean([r["avg_dmg_taken"] for r in rows])), 1),
            "avg_blocks": round(float(np.mean([r["avg_blocks"] for r in rows])), 2),
            "avg_specials": round(float(np.mean([r["avg_specials"] for r in rows])), 2),
            "avg_throws": round(float(np.mean([r["avg_throws"] for r in rows])), 2),
            "avg_dizzies_inf": round(float(np.mean([r["avg_dizzies_inf"] for r in rows])), 2),
            "avg_dizzies_suf": round(float(np.mean([r["avg_dizzies_suf"] for r in rows])), 2),
        },
        "table3_verbs": {
            "active_verbs_count": len(active_verbs),
            "top10": act_pcts[:10],
            "all_actions": act_pcts,
        },
        "table4_per_opponent": [
            {k: v for k, v in r.items() if k != "act_counts"} for r in rows
        ],
    }
    out_p = PROJECT_ROOT / ".game_data" / "behavior_rom_sota.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n================ REAL-ROM BEHAVIOR RUNNER [sf2_routed_sota] ================")
    print("T1 Health :", report["table1_health"])
    print("T2 Combat :", report["table2_combat"])
    print("T3 Verbs  : active=", len(active_verbs), "top8=", act_pcts[:8])
    print("T4 Per-Opp:", " | ".join(f"{r['name']}:{r['win_rate']*100:.0f}%" for r in rows))
    print("============================================================================")


if __name__ == "__main__":
    main()
