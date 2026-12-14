"""Rule-grounded Ryu Compass Policy (strictly using the shared 72-dim ObsAdapter & 29 legal actions)
to screen the human core loop on both Rust `sf2-sim` and real `snes9x_libretro.dll` (Diff 7),
and automatically capture authentic cold-boot Level-7 Round-1 oracle states for all 11 opponents.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from reference.rom_env import run_arcade_1cc_policy
from reference.snes_oracle import SnesOracle
from training.sf2_env import CHAR_NAMES


class RyuCompassPolicy:
    """Pure Markovian rule-grounded Ryu policy operating strictly on `obs[72]` & `mask[29]`."""

    def __init__(self, seed: int = 0) -> None:
        self.t = 0
        self.rng = np.random.default_rng(seed)

    def reset_hidden(self) -> None:
        self.t = 0

    def __call__(self, obs: np.ndarray, mask: int) -> int:
        self.t += 1
        rel_dx = float(obs[1]) * 256.0
        abs_dx = float(obs[2]) * 256.0
        self_h = float(obs[3]) * 128.0
        opp_h = float(obs[4]) * 128.0
        self_dizzy = obs[21] > 0.5
        opp_dizzy = obs[22] > 0.5
        self_air = obs[35] > 0.5
        opp_atk = obs[45] > 0.5
        opp_air = obs[46] > 0.5
        opp_hb = obs[47] > 0.5
        self_proj_busy = obs[51] > 0.5
        opp_proj_live = obs[52] > 0.5
        opp_proj_dx = float(obs[53]) * 256.0
        opp_proj_h = float(obs[54]) * 128.0
        opp_id = int(np.argmax(obs[60:72]))

        def legal(a: int) -> bool:
            return (int(mask) & (1 << a)) != 0

        # 1. Dizzy mash recovery (alternate WALK_BACK and CR_LP to escape fast + guard frame 1)
        if self_dizzy:
            return 2 if (self.t % 2 == 0) else 15

        # 2. Airborne: press j.HK when descending near opponent
        if self_air:
            return 14 if (abs_dx < 75 and self_h < 70) else 0

        # 3. Incoming enemy projectile defense / duck / jump
        if opp_proj_live and 0 < opp_proj_dx < 110:
            # Sagat High Tiger Shot (h > 55 -> Y ~ 125): duck cleanly under it!
            if opp_id == 9 and opp_proj_h > 52:
                return 3  # CROUCH
            # Close projectile: crouch-block cleanly
            if opp_proj_dx < 68:
                return 4  # CROUCH_BACK
            # Mid projectile: counter-fireball or jump forward over it
            if not self_proj_busy and opp_proj_dx > 85 and legal(25):
                return 25
            return 4

        # 4. Anti-Air against opponent jump-in / Vega wall-dive / Bison Head Stomp!
        if opp_air and abs_dx < 82:
            if abs_dx < 68 and opp_h > 14 and legal(27):
                return 27  # SHORYUKEN_HP (invulnerable anti-air!)
            if abs_dx < 55 and legal(17):
                return 17  # CR_HP meterless anti-air
            return 2  # STAND_BLOCK overhead jump-in!

        # 5. Defensive blocking against grounded opponent attacks!
        if (opp_atk or opp_hb) and abs_dx < 92:
            # Against Dhalsim long pokes, crouch-block up to 135px
            return 4  # CROUCH_BACK blocks lows, mids, specials!
        if opp_id == 7 and opp_atk and abs_dx < 140:
            return 4

        # 6. Punish dizzy opponent with close throw or cr.HK / HP
        if opp_dizzy:
            if abs_dx < 42 and legal(21):
                return 21
            if abs_dx < 68:
                return 20
            return 1

        # 7. Close range: Throw (except Sagat/Bison tiny throwbox -> sweep/DP) or cr.MK / cr.HK / SRK
        if abs_dx < 40:
            if opp_id not in (8, 9) and (self.t % 3 == 0) and legal(21):
                return 21  # THROW_FWD (46 dmg unblockable!)
            if (self.t % 4 == 0) and legal(26):
                return 26  # SRK_LP reversal
            return 19 if (self.t % 2 == 0) else 20  # cr.MK / cr.HK

        # 8. Footsie / Sweep range (40..78px)
        if abs_dx < 76:
            # Stay defensive vs Zangief SPD range!
            if opp_id == 6 and abs_dx < 62:
                return 2  # walk back out of SPD range!
            if (self.t % 5 == 0) and legal(20):
                return 20  # cr.HK sweep knockdown
            if (self.t % 3 == 0) and legal(19):
                return 19  # cr.MK low poke
            return 4  # crouch-block patiently for punish!

        # 9. Mid/Far Zoning (dx >= 76px): Hadouken trap (avoid blind fireballs into Bison Psycho Crusher!)
        if abs_dx >= 76:
            if opp_id == 8:  # M. Bison: don't spam raw fireballs at mid range; block & sweep/DP!
                if abs_dx > 130 and not self_proj_busy and (self.t % 12 == 0) and legal(25):
                    return 25
                return 1 if abs_dx > 90 else 4
            if not self_proj_busy and (self.t % 4 == 0):
                act = 23 if (self.t % 8 == 0) else 25  # alternate slow LP / fast HP Hadouken
                if legal(act):
                    return act
            # Keep ideal mid-screen spacing
            return 1 if abs_dx > 125 else 4


def main() -> None:
    oracle_dir = PROJECT_ROOT / ".game_data" / "oracle_states"
    oracle_dir.mkdir(parents=True, exist_ok=True)

    # Run across the 4 different Match-1 ladder permutations (delays 0, 3, 7, 41) to capture ALL 11 opponents!
    results = []
    for delay in [0, 3, 7, 41]:
        policy = RyuCompassPolicy(seed=delay)
        with SnesOracle(render_video=False) as o:
            res = run_arcade_1cc_policy(
                o,
                policy,
                extra_select_delay=delay,
                max_frames=90000,
                stride=2,
                save_states_dir=oracle_dir,
            )
        results.append({"delay": delay, **res})
        print(
            f"[Compass delay={delay:2d}] outcome={res['outcome']:<9} wins={res['matches_won']:2d}/11 "
            f"fought={res['opponents_fought']} beaten={res['opponents_beaten']}"
        )

    captured = sorted(p.name for p in oracle_dir.glob("opp_*_diff7.state"))
    print(f"\nCaptured Level-7 ROM oracle states ({len(captured)}/11): {captured}")
    (PROJECT_ROOT / ".game_data" / "compass_rom_results.json").write_text(
        json.dumps({"captured": captured, "runs": results}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
