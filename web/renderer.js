// 1:1 SNES Street Fighter II: The World Warrior HTML5 Canvas Renderer
// Renders natively in exact 256x224 SNES coordinate space scaled cleanly with
// imageSmoothingEnabled = false for crisp authentic arcade pixels.

(function (global) {
  "use strict";

  const SNES_W = 256;
  const SNES_H = 224;
  const MAX_HP = 176;
  const MAX_STUN = 30;

  class SF2Renderer {
    constructor(canvas, assetStore) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d", { alpha: false });
      this.assets = assetStore;
      this.overlays = {
        boxes: true,
        stun: true,
        rl: true,
      };
      // Offscreen native 256x224 SNES framebuffer for crisp 1:1 pixel blitting
      this.fb = document.createElement("canvas");
      this.fb.width = SNES_W;
      this.fb.height = SNES_H;
      this.fctx = this.fb.getContext("2d", { alpha: false });
      this.fctx.imageSmoothingEnabled = false;
      this.ctx.imageSmoothingEnabled = false;
    }

    render(frame, meta) {
      const ctx = this.fctx;
      ctx.imageSmoothingEnabled = false;

      // Clear full 256x224 SNES screen to pure black (matching top 24px SNES overscan bar)
      ctx.fillStyle = "#000000";
      ctx.fillRect(0, 0, SNES_W, SNES_H);

      if (!frame) {
        this._drawEmptyNotice(ctx);
        this._present();
        return;
      }

      const camX = Number(frame.cam_x ?? 128);
      const hitstop = Number(frame.hitstop ?? 0);
      const oppId = frame.p2 ? Number(frame.p2.cid ?? meta?.opponent_id ?? 0) : Number(meta?.opponent_id ?? 0);

      // 1. Authentic SNES Stage Background (with gentle horizontal parallax from cam_x)
      const stageImg = this.assets.getStage(oppId);
      if (stageImg) {
        const parallaxX = Math.round((128 - camX) * 0.12);
        // Edge-clamped stretch so parallax never reveals side seams
        ctx.drawImage(stageImg, parallaxX - 12, 0, SNES_W + 24, SNES_H);
      }

      // 2. Authentic SNES Fighters (P2 then P1 so attacker sits cleanly in front when overlapping)
      const p1 = frame.p1;
      const p2 = frame.p2;
      const p1Attacking = p1 && (p1.state === 10 || p1.state === 12);
      if (p1Attacking) {
        this._drawFighter(ctx, p2, camX, frame.f, hitstop);
        this._drawFighter(ctx, p1, camX, frame.f, hitstop);
      } else {
        this._drawFighter(ctx, p1, camX, frame.f, hitstop);
        this._drawFighter(ctx, p2, camX, frame.f, hitstop);
      }

      // 3. Authentic SNES Projectiles (Hadouken fireball!)
      if (Array.isArray(frame.projs)) {
        for (const proj of frame.projs) {
          if (proj && proj.live !== false) {
            this._drawProjectile(ctx, proj, camX);
          }
        }
      }

      // 4. Toggleable Exact Hitbox / Hurtbox / Pushbox Overlays
      if (this.overlays.boxes) {
        this._drawBoxes(ctx, p1, camX);
        this._drawBoxes(ctx, p2, camX);
      }

      // 5. Authentic SF2 SNES Top HUD (HP bars, real extracted KO badge, timer, names, rounds)
      this._drawSnesHud(ctx, frame, meta);

      // 6. Toggleable In-Canvas Stun/Dizzy Bars
      if (this.overlays.stun) {
        this._drawStunMeters(ctx, p1, p2);
      }

      // 7. Toggleable In-Canvas RL Action & Reward Telemetry Pill
      if (this.overlays.rl && frame.rl) {
        this._drawRlOverlay(ctx, frame.rl, frame.f, hitstop);
      }

      this._present();
    }

    _drawFighter(ctx, f, camX, frameIndex, hitstop) {
      if (!f) return;
      const resolved = this.assets.getFighterSprite(f, frameIndex);
      if (!resolved) return;

      const { img, meta } = resolved;
      let sx = Math.round(Number(f.x) - camX);
      const sy = Math.round(Number(f.y));
      const facing = Number(f.facing ?? 1) >= 0 ? 1 : -1;
      const nativeFacing = Number(meta.native_facing ?? 1) >= 0 ? 1 : -1;
      const flip = facing !== nativeFacing;

      // Subtle authentic SNES hitstun vibration during hitstop
      if (hitstop > 0 && (f.state === 14 || f.state === 8)) {
        sx += frameIndex % 2 === 0 ? -2 : 2;
      }

      ctx.save();
      ctx.translate(sx, sy);
      if (flip) {
        ctx.scale(-1, 1);
      }
      ctx.drawImage(img, -meta.anchor_x, -meta.anchor_y);
      ctx.restore();

      // Authentic dizzy indicator above head when dizzy > 0
      if (Number(f.dizzy ?? 0) > 0) {
        const t = frameIndex * 0.25;
        ctx.save();
        for (let i = 0; i < 3; i++) {
          const ang = t + (i * Math.PI * 2) / 3;
          const bx = Math.round(sx + Math.cos(ang) * 14);
          const by = Math.round(sy - 82 + Math.sin(ang) * 4);
          ctx.fillStyle = "#ffd800";
          ctx.fillRect(bx - 2, by - 1, 4, 2);
          ctx.fillStyle = "#ffffff";
          ctx.fillRect(bx - 1, by - 1, 2, 1);
        }
        ctx.restore();
      }
    }

    _drawProjectile(ctx, proj, camX) {
      const sprite = this.assets.getProjectileSprite();
      if (!sprite) return;
      const { img, meta } = sprite;
      const sx = Math.round(Number(proj.x) - camX);
      const sy = Math.round(Number(proj.y));
      const facing = Number(proj.facing ?? 1) >= 0 ? 1 : -1;
      const flip = facing !== Number(meta.native_facing ?? 1);

      ctx.save();
      ctx.translate(sx, sy);
      if (flip) {
        ctx.scale(-1, 1);
      }
      ctx.drawImage(img, -meta.anchor_x, -meta.anchor_y);
      ctx.restore();
    }

    _drawBoxes(ctx, f, camX) {
      if (!f) return;
      const drawRect = (box, stroke, fill) => {
        if (!Array.isArray(box) || box.length < 4) return;
        const x = Math.round(box[0] - camX) + 0.5;
        const y = Math.round(box[1]) + 0.5;
        const w = Math.max(1, Math.round(box[2]));
        const h = Math.max(1, Math.round(box[3]));
        ctx.fillStyle = fill;
        ctx.fillRect(x, y, w, h);
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 1;
        ctx.strokeRect(x, y, w, h);
      };

      // Exact Z-order: pushbox (blue) -> hurtbox (green) -> hitbox (red)
      drawRect(f.push_box, "rgba(56, 189, 248, 0.95)", "rgba(56, 189, 248, 0.16)");
      drawRect(f.hurt_box, "rgba(74, 222, 128, 0.95)", "rgba(74, 222, 128, 0.14)");
      drawRect(f.atk_box, "rgba(255, 52, 52, 1.0)", "rgba(255, 42, 42, 0.28)");
    }

    _drawSnesHud(ctx, frame, meta) {
      const p1 = frame.p1 || {};
      const p2 = frame.p2 || {};
      const hp1 = Math.max(0, Math.min(MAX_HP, Number(p1.hp ?? 0)));
      const hp2 = Math.max(0, Math.min(MAX_HP, Number(p2.hp ?? 0)));
      const frac1 = hp1 / MAX_HP;
      const frac2 = hp2 / MAX_HP;

      const barY = 34;
      const barH = 9;
      const barW = 90;
      const p1Left = 30;
      const p2Left = 136;

      // White outer border matching authentic SF2 SNES HP chrome
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(p1Left - 1, barY - 1, barW + 2, barH + 2);
      ctx.fillRect(p2Left - 1, barY - 1, barW + 2, barH + 2);

      // Authentic red depleted backdrop
      ctx.fillStyle = "#d92216";
      ctx.fillRect(p1Left, barY, barW, barH);
      ctx.fillRect(p2Left, barY, barW, barH);

      // Authentic SF2 yellow remaining HP draining INWARD toward the center KO badge
      const fillW1 = Math.round(barW * frac1);
      const fillW2 = Math.round(barW * frac2);
      ctx.fillStyle = "#ffe000";
      ctx.fillRect(p1Left + (barW - fillW1), barY, fillW1, barH);
      ctx.fillRect(p2Left, barY, fillW2, barH);

      // Authentic extracted SNES KO badge right in the center!
      const koImg = this.assets.getHudImage("ko");
      if (koImg) {
        ctx.drawImage(koImg, Math.round(128 - koImg.width / 2), 31);
      }

      // Authentic SF2 countdown timer directly under KO badge
      const timerStr = String(Math.max(0, Math.min(99, Number(frame.timer ?? 99)))).padStart(2, "0");
      this._drawArcadeText(ctx, timerStr, 128, 56, "center", "#ffd800", "#1b369c", 11);

      // Character names under HP bars
      const p1Name = global.SF2Assets.charName(p1.cid ?? 0);
      const p2Name =
        (meta && meta.opponent_name ? String(meta.opponent_name).toUpperCase() : null) ||
        global.SF2Assets.charName(p2.cid ?? 0);
      this._drawArcadeText(ctx, p1Name, p1Left + 1, 53, "left", "#ffd800", "#1b369c", 8);
      this._drawArcadeText(ctx, p2Name, p2Left + barW - 1, 53, "right", "#ffd800", "#1b369c", 8);

      // Round victory icons (V badges above bars)
      const r1 = Number(p1.rounds ?? 0);
      const r2 = Number(p2.rounds ?? 0);
      for (let i = 0; i < 2; i++) {
        this._drawRoundPip(ctx, p1Left + 4 + i * 10, 27, i < r1);
        this._drawRoundPip(ctx, p2Left + barW - 6 - i * 10, 27, i < r2);
      }
    }

    _drawRoundPip(ctx, cx, cy, won) {
      ctx.fillStyle = won ? "#ffd800" : "rgba(255,255,255,0.18)";
      ctx.fillRect(cx - 3, cy - 3, 6, 6);
      if (won) {
        ctx.strokeStyle = "#b51f16";
        ctx.lineWidth = 1;
        ctx.strokeRect(cx - 3.5, cy - 3.5, 7, 7);
      }
    }

    _drawStunMeters(ctx, p1, p2) {
      const drawBar = (x, stun, dizzy, alignRight) => {
        const w = 54;
        const h = 4;
        const y = 57;
        const frac = Math.max(0, Math.min(1, Number(stun ?? 0) / MAX_STUN));
        const fillW = Math.round(w * frac);
        ctx.fillStyle = "rgba(8, 12, 24, 0.8)";
        ctx.fillRect(x - 1, y - 1, w + 2, h + 2);
        ctx.fillStyle = dizzy > 0 ? "#ff3b3b" : frac > 0.7 ? "#f59e0b" : "#38bdf8";
        if (alignRight) {
          ctx.fillRect(x + (w - fillW), y, fillW, h);
        } else {
          ctx.fillRect(x, y, fillW, h);
        }
      };
      if (p1) drawBar(30, p1.stun, p1.dizzy, false);
      if (p2) drawBar(226 - 54, p2.stun, p2.dizzy, true);
    }

    _drawRlOverlay(ctx, rl, frameIdx, hitstop) {
      const actText = global.SF2Assets.formatAction(rl.action);
      const rew = Number(rl.reward ?? 0);
      const rewSign = rew > 0 ? "+" : "";
      const rewText = `R ${rewSign}${rew.toFixed(3)}`;

      ctx.save();
      ctx.fillStyle = "rgba(7, 10, 22, 0.78)";
      ctx.fillRect(4, SNES_H - 16, SNES_W - 8, 13);
      ctx.strokeStyle = "rgba(255, 216, 0, 0.45)";
      ctx.lineWidth = 1;
      ctx.strokeRect(4.5, SNES_H - 15.5, SNES_W - 9, 12);

      ctx.font = "bold 7px monospace";
      ctx.textBaseline = "middle";
      ctx.textAlign = "left";
      ctx.fillStyle = "#ffe066";
      ctx.fillText(actText, 8, SNES_H - 9);

      ctx.textAlign = "center";
      ctx.fillStyle = rew > 0 ? "#4ade80" : rew < 0 ? "#ff6b6b" : "#cbd5f5";
      ctx.fillText(rewText, 162, SNES_H - 9);

      ctx.textAlign = "right";
      ctx.fillStyle = hitstop > 0 ? "#fb923c" : "#94a3b8";
      ctx.fillText(`F:${frameIdx} HS:${hitstop}`, SNES_W - 8, SNES_H - 9);
      ctx.restore();
    }

    _drawArcadeText(ctx, text, x, y, align, fill, stroke, px) {
      ctx.save();
      ctx.font = `900 ${px}px "Arial Black", Impact, sans-serif`;
      ctx.textAlign = align;
      ctx.textBaseline = "alphabetic";
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = stroke;
      ctx.strokeText(text, x, y);
      ctx.fillStyle = fill;
      ctx.fillText(text, x, y);
      ctx.restore();
    }

    _drawEmptyNotice(ctx) {
      ctx.fillStyle = "#080d22";
      ctx.fillRect(0, 0, SNES_W, SNES_H);
      this._drawArcadeText(ctx, "NO REPLAY LOADED", 128, 110, "center", "#ffd800", "#1b369c", 10);
      this._drawArcadeText(ctx, "SELECT OR DROP .sf2replay", 128, 128, "center", "#cbd5f5", "#000000", 7);
    }

    _present() {
      this.ctx.imageSmoothingEnabled = false;
      this.ctx.drawImage(this.fb, 0, 0, this.canvas.width, this.canvas.height);
    }
  }

  global.SF2Renderer = SF2Renderer;
})(window);
