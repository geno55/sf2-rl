// 100% Real-Asset SNES Texture Manifest Loader & Sprite Resolver
// Zero hand-drawn substitutes: every sprite, stage, portrait, fireball, and HUD emblem
// comes directly from `.game_data/Textures/` served over `/assets/*`.

(function (global) {
  "use strict";

  const ACTION_NAMES = [
    "NEUTRAL",
    "WALK_FWD",
    "WALK_BACK / BLK",
    "CROUCH",
    "CR_BACK / LOW_BLK",
    "CROUCH_FWD",
    "JUMP_UP",
    "JUMP_FWD",
    "JUMP_BACK",
    "st.LP",
    "st.MP",
    "st.HP",
    "st.LK",
    "st.MK",
    "st.HK",
    "cr.LP",
    "cr.MP",
    "cr.HP",
    "cr.LK",
    "cr.MK",
    "cr.HK",
    "THROW F+HP",
    "THROW B+HP",
    "HADOUKEN_LP",
    "HADOUKEN_MP",
    "HADOUKEN_HP",
    "SHORYUKEN_LP",
    "SHORYUKEN_HP",
    "TATSU_LK",
  ];

  const STATE_NAMES = {
    0: "STAND",
    2: "CROUCH",
    4: "AIRBORNE",
    6: "TURN",
    8: "GUARD",
    10: "NORMAL",
    12: "SPECIAL",
    14: "HITSTUN",
    16: "WIN",
    18: "LOSE",
    20: "THROWN",
  };

  const CHAR_NAMES = [
    "RYU",
    "E.HONDA",
    "BLANKA",
    "GUILE",
    "KEN",
    "CHUN-LI",
    "ZANGIEF",
    "DHALSIM",
    "M.BISON",
    "SAGAT",
    "BALROG",
    "VEGA",
  ];

  class AssetStore {
    constructor() {
      this.manifest = null;
      this.images = new Map(); // relPath -> HTMLImageElement
      this.failed = [];
      this.loadedCount = 0;
      this.totalCount = 0;
    }

    async load() {
      const resp = await fetch("/api/assets/manifest", { cache: "no-cache" });
      if (!resp.ok) {
        throw new Error(`Manifest load failed (${resp.status})`);
      }
      this.manifest = await resp.json();

      const paths = new Set();
      const collect = (obj) => {
        if (!obj || typeof obj !== "object") return;
        for (const v of Object.values(obj)) {
          if (v && typeof v === "object" && typeof v.path === "string") {
            paths.add(v.path);
          }
        }
      };
      collect(this.manifest.sprites);
      collect(this.manifest.stages);
      collect(this.manifest.portraits);
      collect(this.manifest.hud);

      this.totalCount = paths.size;
      this.loadedCount = 0;
      this.failed = [];

      const jobs = Array.from(paths).map(
        (rel) =>
          new Promise((resolve) => {
            const img = new Image();
            img.decoding = "async";
            img.onload = () => {
              this.images.set(rel, img);
              this.loadedCount += 1;
              resolve();
            };
            img.onerror = () => {
              this.failed.push(rel);
              console.error(`[SF2Assets] Failed to load /assets/${rel}`);
              resolve();
            };
            img.src = `/assets/${rel}`;
          })
      );

      await Promise.all(jobs);
      return this;
    }

    getImage(relPath) {
      return this.images.get(relPath) || null;
    }

    getStage(opponentId) {
      if (!this.manifest) return null;
      const key = String(opponentId ?? "default");
      const entry =
        this.manifest.stages[key] ||
        this.manifest.stages.default ||
        this.manifest.stages["0"];
      return entry ? this.getImage(entry.path) : null;
    }

    getPortraitUrl(cid) {
      if (!this.manifest) return "";
      const entry =
        this.manifest.portraits[String(cid)] || this.manifest.portraits["0"];
      return entry ? `/assets/${entry.path}` : "";
    }

    getHudImage(key) {
      if (!this.manifest || !this.manifest.hud[key]) return null;
      return this.getImage(this.manifest.hud[key].path);
    }

    getHudUrl(key) {
      if (!this.manifest || !this.manifest.hud[key]) return "";
      return `/assets/${this.manifest.hud[key].path}`;
    }

    getProjectileSprite() {
      if (!this.manifest || !this.manifest.sprites) return null;
      const meta = this.manifest.sprites.proj_hadouken;
      if (!meta) return null;
      const img = this.getImage(meta.path);
      return img ? { img, meta } : null;
    }

    /**
     * Resolve the exact authentic SNES fighter sprite + anchor metadata for `fighter`.
     */
    getFighterSprite(fighter, frameIndex) {
      if (!this.manifest || !this.manifest.sprites || !fighter) return null;
      const cid = Number(fighter.cid ?? 0);
      const state = Number(fighter.state ?? 0);
      const move = Number(fighter.move ?? 0);
      const y = Number(fighter.y ?? 192);
      const dizzy = Number(fighter.dizzy ?? 0);

      let spriteKey = null;

      if (cid === 0) {
        // Ryu has 11 dedicated authentic SNES action poses!
        if (dizzy > 0 || state === 14 || state === 20 || state === 18) {
          spriteKey = "ryu_hit";
        } else if (state === 8) {
          spriteKey = "ryu_guard";
        } else if (state === 12) {
          // Special move: Hadouken / Shoryuken / Tatsumaki
          if (move === 26 || move === 27 || move === 2 || (y < 180 && move !== 28 && move !== 3)) {
            spriteKey = "ryu_shoryuken";
          } else if (move === 28 || move === 29 || move === 3) {
            spriteKey = "ryu_tatsu";
          } else {
            spriteKey = "ryu_hadouken";
          }
        } else if (state === 10) {
          // Normal / throw: kicks vs punches
          const isKick =
            (move >= 12 && move <= 14) ||
            (move >= 18 && move <= 20) ||
            move === 4 ||
            move === 5 ||
            move === 6;
          spriteKey = isKick ? "ryu_kick" : "ryu_punch";
        } else if (state === 4 || y < 186) {
          spriteKey = "ryu_jump";
        } else if (state === 2) {
          spriteKey = "ryu_crouch";
        } else {
          // Stand / walk subtle animation toggle
          const walkToggle = move === 1 || move === 2 ? Math.floor(frameIndex / 6) % 2 === 1 : false;
          spriteKey = walkToggle ? "ryu_walk" : "ryu_stand";
        }
      } else {
        const pad = String(Math.max(0, Math.min(11, cid))).padStart(2, "0");
        const inAction = state === 10 || state === 12 || state === 4 || state === 14 || y < 186;
        spriteKey = inAction ? `fighter_${pad}_action` : `fighter_${pad}_stand`;
      }

      const meta =
        this.manifest.sprites[spriteKey] ||
        this.manifest.sprites[`fighter_${String(cid).padStart(2, "0")}_stand`] ||
        this.manifest.sprites.ryu_stand;
      if (!meta) return null;
      const img = this.getImage(meta.path);
      return img ? { key: spriteKey, img, meta } : null;
    }
  }

  global.SF2Assets = {
    AssetStore,
    ACTION_NAMES,
    STATE_NAMES,
    CHAR_NAMES,
    formatAction(actionId) {
      if (actionId === null || actionId === undefined) return "—";
      const idx = Number(actionId);
      const name = ACTION_NAMES[idx] || `ACT_${idx}`;
      return `#${idx} ${name}`;
    },
    formatState(stateCode) {
      return STATE_NAMES[Number(stateCode)] || `ST_${stateCode}`;
    },
    charName(cid) {
      return CHAR_NAMES[Number(cid)] || `CHAR_${cid}`;
    },
  };
})(window);
