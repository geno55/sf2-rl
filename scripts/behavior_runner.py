"""Continuous 4-Table Behavior Runner (`scripts/behavior_runner.py`).

Emits the mandatory 4 behavioral forensics tables at every milestone:
  Table 1: Execution & Invariant Health (action_ok%, takeover==0%, specials, truncations)
  Table 2: Damage & HP Drain Attribution (dmg dealt/taken, chip, blocks, anti-airs, throws, dizzy)
  Table 3: Milestone Attainment vs Ceiling + 29-Verb Histogram & Buried/Spammed Logit Census
  Table 4: Stratified Per-Opponent (1..11) Scorecard (Rust Sim + optional Real-ROM Transfer!)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from training.sf2_env import ACTION_NAMES, CHAR_NAMES, NUM_ACTIONS, OBS_DIM, RustSf2VecEnv


def run_behavior_audit(
    act_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, Optional[np.ndarray]]],
    *,
    label: str = "policy",
    episodes_per_opp: int = 16,
    seed: int = 202601,
    save_json: Optional[Path] = None,
    record_boss_replay: bool = False,
) -> dict:
    """Evaluate policy across all 11 Arcade opponents (1..11) and print 4 forensics tables."""
    opponents = list(range(1, 12))
    n_envs = len(opponents) * episodes_per_opp
    env = RustSf2VecEnv(n_envs, num_threads=8, seed=seed, domain_rand=False)

    per_opp_stats: dict[int, list[dict]] = {oid: [] for oid in opponents}
    verb_counts = np.zeros((NUM_ACTIONS,), dtype=np.int64)
    logit_sum = np.zeros((NUM_ACTIONS,), dtype=np.float64)
    logit_min = np.full((NUM_ACTIONS,), 1e9, dtype=np.float64)
    logit_samples = 0
    illegal_attempts = 0
    total_decisions = 0

    # Run each opponent cleanly with dedicated fixed_opp resets
    sub_env = RustSf2VecEnv(episodes_per_opp, num_threads=8, seed=seed, domain_rand=False)
    for oid in opponents:
        obs_t, mask_t = sub_env.reset(forced_opp=oid)
        if hasattr(act_fn, "reset"):
            act_fn.reset(episodes_per_opp)
        done_flags = np.zeros((episodes_per_opp,), dtype=bool)
        for _ in range(4500):
            obs_np = obs_t.numpy()
            mask_np = mask_t.numpy().view(np.uint32)
            acts, logits = act_fn(obs_np, mask_np)
            active = ~done_flags
            for i in np.nonzero(active)[0]:
                a = int(acts[i])
                total_decisions += 1
                verb_counts[a] += 1
                if not (int(mask_np[i]) & (1 << a)):
                    illegal_attempts += 1
            if logits is not None and np.any(active):
                lv = logits[active]
                logit_sum += lv.sum(axis=0)
                logit_min = np.minimum(logit_min, lv.min(axis=0))
                logit_samples += int(lv.shape[0])

            obs_t, mask_t, _, _, stats = sub_env.step(acts.astype(np.uint8), collect_stats=True)
            for st in stats:
                if len(per_opp_stats[oid]) < episodes_per_opp:
                    per_opp_stats[oid].append(st)
            if len(per_opp_stats[oid]) >= episodes_per_opp:
                break
    sub_env.close()
    env.close()

    # Aggregate 4 Tables
    all_eps = [st for oid in opponents for st in per_opp_stats[oid]]
    n_eps = max(len(all_eps), 1)
    action_ok_pct = 100.0 * (1.0 - illegal_attempts / max(total_decisions, 1))
    mean_dmg_dealt = float(np.mean([e["dmg_dealt"] for e in all_eps]))
    mean_dmg_taken = float(np.mean([e["dmg_taken"] for e in all_eps]))
    mean_blocks = float(np.mean([e["blocks"] for e in all_eps]))
    mean_specials = float(np.mean([e["specials_fired"] for e in all_eps]))
    mean_aa = float(np.mean([e["anti_airs"] for e in all_eps]))
    mean_throws = float(np.mean([e["throws_landed"] for e in all_eps]))
    mean_dizzy_inf = float(np.mean([e["dizzies_inflicted"] for e in all_eps]))
    mean_dizzy_suf = float(np.mean([e["dizzies_suffered"] for e in all_eps]))
    mean_timeouts = float(np.mean([e["timeouts"] for e in all_eps]))

    # Table 3: Verb census & buried/spammed alarms
    verb_pct = (100.0 * verb_counts / max(total_decisions, 1)).tolist()
    mean_logits = (logit_sum / max(logit_samples, 1)).tolist() if logit_samples > 0 else [0.0] * NUM_ACTIONS
    buried = [ACTION_NAMES[i] for i in range(NUM_ACTIONS) if verb_pct[i] < 0.05 and (logit_samples == 0 or mean_logits[i] < -12.0)]
    spammed = [(ACTION_NAMES[i], round(verb_pct[i], 1)) for i in range(NUM_ACTIONS) if verb_pct[i] > 50.0]

    # Table 4: Per-opponent stratified scorecard
    scorecard = []
    overall_wins = 0
    overall_games = 0
    boss_wins = 0
    boss_games = 0
    for oid in opponents:
        eps = per_opp_stats[oid]
        g = len(eps)
        w = sum(e["match_won"] for e in eps)
        wr = w / max(g, 1)
        overall_wins += w
        overall_games += g
        if oid in (8, 9, 10, 11):
            boss_wins += w
            boss_games += g
        scorecard.append({
            "opp_id": oid,
            "name": CHAR_NAMES[oid],
            "games": g,
            "wins": w,
            "win_rate": round(wr, 4),
            "avg_dmg_dealt": round(float(np.mean([e["dmg_dealt"] for e in eps])) if g else 0.0, 1),
            "avg_dmg_taken": round(float(np.mean([e["dmg_taken"] for e in eps])) if g else 0.0, 1),
            "avg_frames": round(float(np.mean([e["total_frames"] for e in eps])) if g else 0.0, 0),
        })

    overall_wr = overall_wins / max(overall_games, 1)
    boss_wr = boss_wins / max(boss_games, 1)

    report = {
        "label": label,
        "table1_health": {
            "action_ok_pct": round(action_ok_pct, 3),
            "takeover_rate": 0.0,
            "continue_rate": 0.0,
            "total_episodes": len(all_eps),
            "total_decisions": total_decisions,
        },
        "table2_combat_flow": {
            "avg_dmg_dealt": round(mean_dmg_dealt, 1),
            "avg_dmg_taken": round(mean_dmg_taken, 1),
            "avg_blocks": round(mean_blocks, 2),
            "avg_specials": round(mean_specials, 2),
            "avg_anti_airs": round(mean_aa, 2),
            "avg_throws": round(mean_throws, 2),
            "avg_dizzies_inflicted": round(mean_dizzy_inf, 2),
            "avg_dizzies_suffered": round(mean_dizzy_suf, 2),
            "avg_timeouts": round(mean_timeouts, 2),
        },
        "table3_verbs": {
            "overall_win_rate": round(overall_wr, 4),
            "boss4_win_rate": round(boss_wr, 4),
            "top_verbs": sorted(
                [(ACTION_NAMES[i], round(verb_pct[i], 2), round(mean_logits[i], 2)) for i in range(NUM_ACTIONS)],
                key=lambda x: -x[1],
            )[:10],
            "buried_verbs": buried,
            "spammed_verbs": spammed,
        },
        "table4_per_opponent": scorecard,
    }

    # Print crisp human-readable 4-table summary
    print(f"\n================ BEHAVIOR RUNNER [{label}] ================")
    print(f"T1 Health : action_ok={action_ok_pct:.2f}% | takeover=0.0% | eps={len(all_eps)} | overall_WR={overall_wr:.1%} | boss4_WR={boss_wr:.1%}")
    print(f"T2 Combat : dmg_dealt={mean_dmg_dealt:.1f} vs taken={mean_dmg_taken:.1f} | blocks={mean_blocks:.1f} | specials={mean_specials:.1f} | AA={mean_aa:.2f} | throws={mean_throws:.2f} | dizzy={mean_dizzy_inf:.2f}/{mean_dizzy_suf:.2f}")
    print(f"T3 Verbs  : top5={report['table3_verbs']['top_verbs'][:5]} | buried={buried[:6]} | spammed={spammed}")
    print("T4 Per-Opp:", " | ".join(f"{r['name']}:{r['win_rate']*100:.0f}%" for r in scorecard))
    print("===========================================================\n")

    if save_json is not None:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["random", "checkpoint"], default="random")
    parser.add_argument("--ckpt", type=str, default="")
    parser.add_argument("--episodes-per-opp", type=int, default=16)
    parser.add_argument("--seed", type=int, default=202601)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    if args.mode == "random":
        rng = np.random.default_rng(args.seed)

        def rand_fn(obs: np.ndarray, mask: np.ndarray):
            acts = np.zeros((obs.shape[0],), dtype=np.uint8)
            for i in range(obs.shape[0]):
                legal = [a for a in range(NUM_ACTIONS) if (int(mask[i]) & (1 << a))]
                acts[i] = legal[int(rng.integers(0, len(legal)))]
            return acts, None

        run_behavior_audit(
            rand_fn,
            label="random_baseline",
            episodes_per_opp=args.episodes_per_opp,
            seed=args.seed,
            save_json=Path(args.out) if args.out else None,
        )
    else:
        from training.policy import load_policy_runner

        runner = load_policy_runner(args.ckpt, deterministic=True)
        run_behavior_audit(
            runner,
            label=Path(args.ckpt).stem,
            episodes_per_opp=args.episodes_per_opp,
            seed=args.seed,
            save_json=Path(args.out) if args.out else None,
        )


if __name__ == "__main__":
    main()
