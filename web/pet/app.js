(() => {
  const params = new URLSearchParams(location.search);
  const transparent = params.get('transparent') === '1';
  const isFullscreen = params.get('mode') === 'fullscreen';
  const fpsLimit = Math.max(15, Math.min(60, Number(params.get('fps') || 30)));
  if (!transparent) document.body.classList.add('studio-bg');
  if (isFullscreen) document.body.classList.add('mode-fullscreen');

  const canvas = document.getElementById('avatar-canvas');
  const bubble = document.getElementById('bubble');
  const bubbleText = document.getElementById('bubble-text');
  const bubbleActions = document.getElementById('bubble-actions');
  const dndBadge = document.getElementById('dnd-badge');
  const voiceHalo = document.getElementById('voice-halo');
  const voiceHaloText = document.getElementById('voice-halo-text');
  const airCursor = document.getElementById('air-cursor');
  const gestureToast = document.getElementById('gesture-toast');
  const focusBanner = document.getElementById('focus-banner');
  const focusText = document.getElementById('focus-text');
  const napVeil = document.getElementById('nap-veil');
  const mediaBar = document.getElementById('media-bar');
  const mediaCover = document.getElementById('media-cover');
  const mediaTitle = document.getElementById('media-title');
  const mediaLyricCur = document.getElementById('media-lyric-cur');
  const mediaLyricNext = document.getElementById('media-lyric-next');
  const ambientHint = document.getElementById('ambient-hint');
  const chatInput = document.getElementById('chat-input');
  const btnSend = document.getElementById('btn-send');
  const btnMic = document.getElementById('btn-mic');
  const btnDnd = document.getElementById('btn-dnd');
  const portraitHud = document.getElementById('portrait-hud');
  const hudClock = document.getElementById('hud-clock');
  const hudDate = document.getElementById('hud-date');
  const hudDsh = document.getElementById('hud-dsh');
  const hudIdentity = document.getElementById('hud-identity');
  const hudVision = document.getElementById('hud-vision');
  const hudAct = document.getElementById('hud-activity');
  const hudMind = document.getElementById('hud-mind');
  const hudEmoText = document.getElementById('hud-emo-text');
  const affectionBar = document.getElementById('affection-bar');
  const voiceRing = document.getElementById('voice-ring');
  const emoFxLayer = document.getElementById('emo-fx-layer');
  const bubbleEmoTag = document.getElementById('bubble-emo-tag');
  const bubbleEq = document.getElementById('bubble-eq');
  const bubbleEqBars = bubbleEq ? Array.from(bubbleEq.querySelectorAll('i')) : [];

  if (isFullscreen) {
    portraitHud?.classList.remove('hidden');
    ambientHint?.classList.remove('hidden');
    const tickClock = () => {
      const now = new Date();
      const pad = n => String(n).padStart(2, '0');
      hudClock.textContent = `${pad(now.getHours())}:${pad(now.getMinutes())}`;
      const weekdays = ['周日', '周一', '周二', '周三', '周四', '周五', '周六'];
      hudDate.textContent = `${now.getMonth() + 1}月${now.getDate()}日 ${weekdays[now.getDay()]}`;
    };
    tickClock();
    setInterval(tickClock, 15_000);
  }

  let avatarReady = false;
  let audioCtx = null;
  let analyser = null;
  let currentAudio = null;
  let mouthValue = 0;
  let peakRms = 0.11;
  let speakTimeBuf = null;
  let speakEnergy = 0;
  let speakPhase = 0;
  let blinkVal = 1.0;
  let nextBlinkAt = performance.now() + 2600;
  let blinkStartAt = 0;
  let bubbleTimer = null;
  let dndActive = false;
  let musicState = { available: false, playing: false, track: null, position: 0, synced_at: 0, lyrics: [], cover_rgb: null, cover_url: '' };
  let musicSwayPhase = 0;
  let musicSwayBlend = 0;
  let motionBounce = 0;
  let motionShake = 0;

  // 实时视觉视线追踪 + A200 裸眼 3D 景深视差状态
  let targetGazeX = 0;
  let targetGazeY = 0;
  let curGazeX = 0;
  let curGazeY = 0;
  let targetParallaxScale = 1.0;
  let curParallaxScale = 1.0;
  let listeningTilt = 0;
  let breathPhase = 0;

  const EXPR_STAGING = {
    '默认': { ax: 0, ay: 0, az: 0, ex: 0, ey: 0 },
    '微笑': { ax: 0, ay: 3, az: -2, ex: 0, ey: 0 },
    '开心': { ax: 0, ay: 6, az: -4, ex: 0, ey: 0.08 },
    '眨眼': { ax: 3, ay: 2, az: -3, ex: 0.12, ey: 0.02 },
    '害羞': { ax: -5, ay: -4, az: 6, ex: -0.35, ey: -0.25 },
    '鼓腮': { ax: 4, ay: -3, az: 5, ex: 0.30, ey: -0.04 },
    '生气': { ax: 0, ay: -5, az: -3, ex: 0, ey: 0.12 },
    '严肃': { ax: 0, ay: -2, az: 0, ex: 0, ey: 0 },
    '惊讶': { ax: 0, ay: 6, az: 2, ex: 0, ey: 0.08 },
    '思考': { ax: 5, ay: 4, az: 8, ex: 0.40, ey: 0.35 },
    '无语': { ax: -3, ay: -2, az: -5, ex: -0.28, ey: -0.08 },
    '悲伤': { ax: -4, ay: -7, az: 6, ex: -0.10, ey: -0.35 },
  };
  let curExprName = '默认';
  let exprResetTimer = null;
  const stgCur = { ax: 0, ay: 0, az: 0, ex: 0, ey: 0 };

  // ---------- 1. 原创零依赖 Canvas 2D 虚拟伴侣渲染引擎（无任何专有模型/SDK 依赖） ----------
  const ctx = canvas ? canvas.getContext('2d') : null;
  let lastFrameMs = 0;

  function resizeAvatarCanvas() {
    if (!canvas) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = window.innerWidth || 340;
    const h = window.innerHeight || 460;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    if (ctx) ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function getAccentHex() {
    const cs = getComputedStyle(document.body);
    return (cs.getPropertyValue('--emo-accent') || '#9b6dff').trim();
  }

  function drawCyberCompanion(w, h, nowMs, dtSec) {
    if (!ctx) return;
    ctx.clearRect(0, 0, w, h);
    const accent = getAccentHex();
    const isPortrait = h > w * 1.25;
    const unit = Math.min(w * (isPortrait ? 0.31 : 0.34), h * (isPortrait ? 0.17 : 0.31)) * curParallaxScale;
    const cx = w * 0.5 - curGazeX * (isPortrait ? 20 : 8) + Math.sin(motionShake * 24) * motionShake * 14;
    const bob = Math.sin(breathPhase) * (unit * 0.045) - motionBounce * (unit * 0.08);
    const cy = h * (isPortrait ? 0.56 : 0.54) + curGazeY * (isPortrait ? 14 : 5) + bob;

    const wantMusicSway = Boolean(musicState.playing && speakEnergy < 0.08 && !dndActive);
    musicSwayBlend += ((wantMusicSway ? 1 : 0) - musicSwayBlend) * 0.05;
    musicSwayPhase += dtSec * 2.4;
    const tiltDeg = (curGazeX * -4) + listeningTilt * 7 + stgCur.az + musicSwayBlend * Math.sin(musicSwayPhase) * 4.5;

    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate((tiltDeg * Math.PI) / 180);

    // 1) 外圈星韵轨道光环（随说话音量扩张）
    const orbitR = unit * (1.28 + mouthValue * 0.14);
    ctx.save();
    ctx.strokeStyle = accent;
    ctx.globalAlpha = 0.28 + mouthValue * 0.45;
    ctx.lineWidth = Math.max(2, unit * 0.022);
    ctx.beginPath();
    ctx.arc(0, 0, orbitR, 0, Math.PI * 2);
    ctx.stroke();

    ctx.globalAlpha = 0.58;
    const orbAngle = nowMs * 0.0011;
    ctx.fillStyle = accent;
    ctx.beginPath();
    ctx.arc(Math.cos(orbAngle) * orbitR, Math.sin(orbAngle) * orbitR, unit * 0.055, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    // 2) 左右对称赛博鱼鳍耳饰
    const finSway = Math.sin(breathPhase * 1.4 + musicSwayPhase) * 0.07;
    for (const side of [-1, 1]) {
      ctx.save();
      ctx.scale(side, 1);
      ctx.translate(unit * 0.82, -unit * 0.28);
      ctx.rotate(0.28 + finSway);
      const fg = ctx.createLinearGradient(0, -unit * 0.4, unit * 0.45, unit * 0.3);
      fg.addColorStop(0, accent);
      fg.addColorStop(1, 'rgba(30, 24, 58, 0.85)');
      ctx.fillStyle = fg;
      ctx.beginPath();
      ctx.moveTo(0, -unit * 0.12);
      ctx.quadraticCurveTo(unit * 0.48, -unit * 0.46, unit * 0.36, unit * 0.26);
      ctx.quadraticCurveTo(unit * 0.12, unit * 0.32, 0, unit * 0.18);
      ctx.closePath();
      ctx.fill();
      ctx.strokeStyle = 'rgba(243, 238, 255, 0.45)';
      ctx.lineWidth = Math.max(1.5, unit * 0.015);
      ctx.stroke();
      ctx.restore();
    }

    // 3) 底部柔和流光鱼尾剪影
    ctx.save();
    ctx.translate(0, unit * 1.05);
    ctx.rotate(Math.sin(breathPhase * 1.3 + musicSwayPhase) * 0.16);
    const tg = ctx.createLinearGradient(0, 0, 0, unit * 0.65);
    tg.addColorStop(0, accent);
    tg.addColorStop(1, 'rgba(155, 109, 255, 0.18)');
    ctx.fillStyle = tg;
    ctx.beginPath();
    ctx.moveTo(0, -unit * 0.08);
    ctx.quadraticCurveTo(-unit * 0.44, unit * 0.42, -unit * 0.18, unit * 0.56);
    ctx.quadraticCurveTo(0, unit * 0.34, 0, unit * 0.28);
    ctx.quadraticCurveTo(0, unit * 0.34, unit * 0.18, unit * 0.56);
    ctx.quadraticCurveTo(unit * 0.44, unit * 0.42, 0, -unit * 0.08);
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    // 4) 核心玻璃球面机身
    const bodyGrad = ctx.createRadialGradient(-unit * 0.28, -unit * 0.32, unit * 0.12, 0, 0, unit * 1.05);
    bodyGrad.addColorStop(0, '#2e2752');
    bodyGrad.addColorStop(0.68, '#17132c');
    bodyGrad.addColorStop(1, '#0d0a1a');
    ctx.fillStyle = bodyGrad;
    ctx.beginPath();
    ctx.arc(0, 0, unit, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = accent;
    ctx.lineWidth = Math.max(2.5, unit * 0.032);
    ctx.stroke();

    // 5) 表情面板（12 套表情 + 视线跟随 + 眨眼 + 实时口型）
    const faceOffsetX = (curGazeX * 0.12 + stgCur.ex * 0.08) * unit;
    const faceOffsetY = (curGazeY * 0.09 + stgCur.ey * 0.06) * unit;
    ctx.save();
    ctx.translate(faceOffsetX, faceOffsetY);

    if (['害羞', '开心', '微笑', '鼓腮', '眨眼'].includes(curExprName)) {
      const blushAlpha = curExprName === '害羞' ? 0.55 : 0.26;
      ctx.fillStyle = `rgba(251, 113, 133, ${blushAlpha})`;
      for (const side of [-1, 1]) {
        ctx.beginPath();
        ctx.ellipse(side * unit * 0.42, unit * 0.18, unit * 0.14, unit * 0.075, 0, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    const eyeY = -unit * 0.06;
    const eyeSpacing = unit * 0.34;
    const pupilDx = Math.max(-1, Math.min(1, curGazeX * 0.9 + stgCur.ex)) * unit * 0.055;
    const pupilDy = Math.max(-1, Math.min(1, curGazeY * 0.7 + stgCur.ey)) * unit * 0.045;

    for (const side of [-1, 1]) {
      const ex = side * eyeSpacing;
      ctx.save();
      ctx.translate(ex, eyeY);
      ctx.strokeStyle = '#f3eeff';
      ctx.fillStyle = '#f3eeff';
      ctx.lineWidth = Math.max(3, unit * 0.048);
      ctx.lineCap = 'round';

      const isWinkClosed = (curExprName === '眨眼' && side === 1);
      if (curExprName === '开心' || isWinkClosed) {
        ctx.beginPath();
        ctx.arc(0, unit * 0.04, unit * 0.14, Math.PI * 1.15, Math.PI * 1.85);
        ctx.stroke();
      } else if (curExprName === '无语') {
        ctx.beginPath();
        ctx.moveTo(-unit * 0.14, 0);
        ctx.lineTo(unit * 0.14, 0);
        ctx.stroke();
      } else {
        const openScale = Math.max(0.08, blinkVal * (curExprName === '惊讶' ? 1.18 : (curExprName === '悲伤' ? 0.82 : 1.0)));
        ctx.save();
        ctx.scale(1, openScale);
        ctx.fillStyle = '#1b1433';
        ctx.beginPath();
        ctx.ellipse(0, 0, unit * 0.145, unit * 0.165, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = accent;
        ctx.beginPath();
        ctx.ellipse(pupilDx, pupilDy, unit * 0.105, unit * 0.125, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = '#ffffff';
        ctx.beginPath();
        ctx.arc(pupilDx - unit * 0.038, pupilDy - unit * 0.045, unit * 0.038, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }

      ctx.strokeStyle = 'rgba(236, 228, 255, 0.85)';
      ctx.lineWidth = Math.max(2, unit * 0.03);
      ctx.beginPath();
      if (curExprName === '生气' || curExprName === '严肃') {
        ctx.moveTo(-unit * 0.13, -unit * 0.24 - side * unit * 0.04);
        ctx.lineTo(unit * 0.13, -unit * 0.24 + side * unit * 0.05);
      } else if (curExprName === '悲伤' || curExprName === '害羞') {
        ctx.moveTo(-unit * 0.13, -unit * 0.24 + side * unit * 0.04);
        ctx.lineTo(unit * 0.13, -unit * 0.24 - side * unit * 0.04);
      } else if (curExprName === '惊讶' || curExprName === '思考') {
        ctx.moveTo(-unit * 0.12, -unit * 0.29);
        ctx.lineTo(unit * 0.12, -unit * 0.26);
      } else {
        ctx.moveTo(-unit * 0.12, -unit * 0.25);
        ctx.lineTo(unit * 0.12, -unit * 0.25);
      }
      ctx.stroke();
      ctx.restore();
    }

    const mouthY = unit * 0.30;
    ctx.strokeStyle = '#f3eeff';
    ctx.fillStyle = '#fb7185';
    ctx.lineWidth = Math.max(2.5, unit * 0.038);
    ctx.lineCap = 'round';
    if (mouthValue > 0.04) {
      const mw = unit * (0.10 + mouthValue * 0.10);
      const mh = unit * (0.04 + mouthValue * 0.17);
      ctx.beginPath();
      ctx.ellipse(0, mouthY, mw, mh, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    } else if (['开心', '微笑', '眨眼'].includes(curExprName)) {
      ctx.beginPath();
      ctx.arc(0, mouthY - unit * 0.05, unit * 0.11, Math.PI * 0.18, Math.PI * 0.82);
      ctx.stroke();
    } else if (curExprName === '惊讶') {
      ctx.beginPath();
      ctx.arc(0, mouthY, unit * 0.065, 0, Math.PI * 2);
      ctx.stroke();
    } else if (curExprName === '鼓腮' || curExprName === '生气' || curExprName === '悲伤') {
      ctx.beginPath();
      ctx.arc(0, mouthY + unit * 0.08, unit * 0.09, Math.PI * 1.18, Math.PI * 1.82);
      ctx.stroke();
    } else {
      ctx.beginPath();
      ctx.moveTo(-unit * 0.085, mouthY);
      ctx.lineTo(unit * 0.085, mouthY);
      ctx.stroke();
    }

    ctx.restore();
    ctx.restore();
  }

  function initAvatarCanvas() {
    if (!canvas || !ctx) return;
    avatarReady = true;
    resizeAvatarCanvas();
    window.addEventListener('resize', resizeAvatarCanvas);

    canvas.addEventListener('click', () => {
      motionBounce = 1.0;
      fetch('/api/pet/interact', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ trigger: 'pet_click', force: true }),
      }).catch(() => {});
    });

    const minFrameMs = 1000 / fpsLimit;
    const tick = (nowMs) => {
      requestAnimationFrame(tick);
      if (nowMs - lastFrameMs < minFrameMs) return;
      const dtSec = Math.min(0.1, (nowMs - (lastFrameMs || nowMs)) / 1000 || 0.033);
      lastFrameMs = nowMs;

      breathPhase += dtSec * 1.7;
      curGazeX += (targetGazeX - curGazeX) * 0.14;
      curGazeY += (targetGazeY - curGazeY) * 0.14;
      curParallaxScale += (targetParallaxScale - curParallaxScale) * 0.08;
      motionBounce *= 0.86;
      motionShake *= 0.84;

      const stgTgt = EXPR_STAGING[curExprName] || EXPR_STAGING['默认'];
      stgCur.ax += (stgTgt.ax - stgCur.ax) * 0.12;
      stgCur.ay += (stgTgt.ay - stgCur.ay) * 0.12;
      stgCur.az += (stgTgt.az - stgCur.az) * 0.12;
      stgCur.ex += (stgTgt.ex - stgCur.ex) * 0.12;
      stgCur.ey += (stgTgt.ey - stgCur.ey) * 0.12;

      if (blinkStartAt === 0 && nowMs >= nextBlinkAt) blinkStartAt = nowMs;
      if (blinkStartAt > 0) {
        const el = nowMs - blinkStartAt;
        if (el < 65) blinkVal = 1.0 - (el / 65);
        else if (el < 155) blinkVal = (el - 65) / 90;
        else {
          blinkVal = 1.0;
          blinkStartAt = 0;
          nextBlinkAt = nowMs + (Math.random() < 0.18 ? 220 : (2600 + Math.random() * 2600));
        }
      } else {
        blinkVal = 1.0;
      }

      let speakingNow = false;
      if (analyser && currentAudio && !currentAudio.paused && !currentAudio.ended) {
        speakingNow = true;
        speakPhase += dtSec;
        if (!speakTimeBuf || speakTimeBuf.length !== analyser.fftSize) {
          speakTimeBuf = new Uint8Array(analyser.fftSize);
        }
        analyser.getByteTimeDomainData(speakTimeBuf);
        let sum = 0;
        for (let i = 0; i < speakTimeBuf.length; i++) {
          const v = (speakTimeBuf[i] - 128) / 128;
          sum += v * v;
        }
        const rms = Math.sqrt(sum / speakTimeBuf.length);
        if (rms > peakRms) peakRms = peakRms * 0.7 + rms * 0.3;
        else peakRms = Math.max(0.085, peakRms * 0.996);
        const normRms = Math.max(0, (rms - 0.014) / Math.max(0.075, peakRms - 0.014));
        const rawOpen = rms < 0.016 ? 0 : Math.min(0.92, Math.pow(normRms, 0.78) * 0.92);
        mouthValue += (rawOpen - mouthValue) * (rawOpen > mouthValue ? 0.46 : 0.28);
        speakEnergy += (Math.min(1, rawOpen * 1.2) - speakEnergy) * 0.12;
      } else {
        mouthValue *= 0.65;
        if (mouthValue < 0.005) mouthValue = 0;
        speakEnergy *= 0.90;
      }

      if (voiceRing) {
        if (speakingNow && mouthValue > 0.04) {
          voiceRing.style.opacity = String(Math.min(0.85, 0.28 + mouthValue * 0.62).toFixed(2));
          voiceRing.style.transform = `scale(${(0.92 + mouthValue * 0.16).toFixed(3)})`;
        } else {
          voiceRing.style.opacity = '0';
        }
      }
      if (bubbleEq && bubbleEqBars.length) {
        if (speakingNow && !bubble.classList.contains('hidden')) {
          bubbleEq.classList.remove('hidden');
          const weights = [0.55, 0.92, 1.0, 0.82, 0.50];
          for (let i = 0; i < bubbleEqBars.length; i++) {
            const jitter = 0.72 + 0.28 * Math.sin(speakPhase * (9 + i * 2.7) + i);
            const px = Math.max(4, Math.round(4 + mouthValue * 16 * weights[i] * jitter));
            bubbleEqBars[i].style.height = `${px}px`;
          }
        } else {
          bubbleEq.classList.add('hidden');
        }
      }

      drawCyberCompanion(window.innerWidth || 340, window.innerHeight || 460, nowMs, dtSec);
    };
    requestAnimationFrame(tick);
  }

  const EMO_UI_META = {
    '默认': { label: '刻鱼鱼 · 沉静', fx: [] },
    '微笑': { label: '刻鱼鱼 · 浅笑', fx: [{ ch: '✦', col: '#c4b5fd', cls: '', x: 67, y: 40, sz: 44 }] },
    '开心': { label: '刻鱼鱼 · 心情正好', fx: [{ ch: '✨', col: '#fcd34d', cls: '', x: 67, y: 38, sz: 54 }, { ch: '♪', col: '#f0abfc', cls: '', x: 28, y: 43, sz: 46 }] },
    '眨眼': { label: '刻鱼鱼 · 俏皮', fx: [{ ch: '✦', col: '#fde047', cls: 'fx-pop', x: 68, y: 39, sz: 56 }] },
    '害羞': { label: '刻鱼鱼 · 有点不好意思', fx: [{ ch: '♡', col: '#fb7185', cls: '', x: 67, y: 39, sz: 52 }, { ch: '♡', col: '#fda4af', cls: '', x: 29, y: 44, sz: 38 }] },
    '鼓腮': { label: '刻鱼鱼 · 气鼓鼓', fx: [{ ch: '💨', col: '#fdba74', cls: 'fx-pop', x: 68, y: 41, sz: 52 }] },
    '生气': { label: '刻鱼鱼 · 认真提醒', fx: [{ ch: '💢', col: '#f87171', cls: 'fx-pop', x: 66, y: 38, sz: 56 }] },
    '严肃': { label: '刻鱼鱼 · 专注办公中', fx: [] },
    '惊讶': { label: '刻鱼鱼 · 咦？', fx: [{ ch: '❗', col: '#38bdf8', cls: 'fx-pop', x: 66, y: 36, sz: 60 }] },
    '思考': { label: '刻鱼鱼 · 思索中', fx: [{ ch: '💭', col: '#93c5fd', cls: '', x: 68, y: 37, sz: 56 }] },
    '无语': { label: '刻鱼鱼 · 无奈', fx: [{ ch: '💧', col: '#7dd3fc', cls: 'fx-drop', x: 66, y: 40, sz: 52 }] },
    '悲伤': { label: '刻鱼鱼 · 略感遗憾', fx: [{ ch: '☁', col: '#64748b', cls: '', x: 70, y: 34, sz: 44 }] },
  };

  function spawnEmotionFx(expression) {
    if (!emoFxLayer) return;
    // 切换情绪时先清掉上一情绪残留的漫画符号，避免跨表情串场
    emoFxLayer.innerHTML = '';
    const meta = EMO_UI_META[expression];
    if (!meta || !meta.fx || !meta.fx.length) return;
    const scaleSz = isFullscreen ? 1.0 : 0.52;
    meta.fx.forEach((spec, idx) => {
      setTimeout(() => {
        const el = document.createElement('div');
        el.className = `emo-fx-item ${spec.cls || ''}`;
        el.textContent = spec.ch;
        el.style.left = `${spec.x}%`;
        el.style.top = `${spec.y}%`;
        el.style.fontSize = `${Math.round(spec.sz * scaleSz)}px`;
        el.style.color = spec.col;
        emoFxLayer.appendChild(el);
        setTimeout(() => el.remove(), 2300);
      }, idx * 140);
    });
  }

  function setEmotionTheme(expression, spawnFx = true) {
    const emo = EMO_UI_META[expression] ? expression : '默认';
    document.body.dataset.emotion = emo;
    const meta = EMO_UI_META[emo];
    if (hudEmoText) hudEmoText.textContent = meta.label;
    if (bubbleEmoTag) bubbleEmoTag.textContent = `✦ ${meta.label}`;
    if (spawnFx) spawnEmotionFx(emo);
  }

  function applyMotion(expression, motion, _hasAudio = false) {
    if (!avatarReady) return;
    if (expression) {
      curExprName = expression;
      setEmotionTheme(expression, true);
      if (exprResetTimer) clearTimeout(exprResetTimer);
      if (expression !== '默认' && expression !== '严肃') {
        exprResetTimer = setTimeout(() => {
          if (!isAudioBusy()) {
            curExprName = '默认';
            setEmotionTheme('默认', false);
          }
        }, 11000);
      }
    }
    if (motion === 'Nod') motionBounce = 1.0;
    else if (motion === 'Shake') motionShake = 1.0;
  }

  let audioQueue = [];
  let activeUtteranceId = '';
  let playingFiller = false;
  let voiceAudio = null;
  let voiceAudioSrc = null;
  let voiceGain = null;
  let fadeStopTimer = null;

  function ensureVoicePlayer() {
    if (!voiceAudio) {
      voiceAudio = new Audio();
      voiceAudio.crossOrigin = 'anonymous';
    }
    try {
      if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      if (audioCtx.state === 'suspended') audioCtx.resume().catch(() => {});
      if (!voiceAudioSrc) {
        voiceAudioSrc = audioCtx.createMediaElementSource(voiceAudio);
        voiceGain = audioCtx.createGain();
        voiceGain.gain.value = 1.0;
        analyser = audioCtx.createAnalyser();
        analyser.fftSize = 512;
        analyser.smoothingTimeConstant = 0.55;
        voiceAudioSrc.connect(voiceGain);
        voiceGain.connect(analyser);
        analyser.connect(audioCtx.destination);
      }
    } catch {
      analyser = null;
    }
    return voiceAudio;
  }

  function resetVoiceGainNow() {
    if (fadeStopTimer) { clearTimeout(fadeStopTimer); fadeStopTimer = null; }
    if (voiceGain && audioCtx) {
      try {
        const now = audioCtx.currentTime;
        voiceGain.gain.cancelScheduledValues(now);
        voiceGain.gain.setValueAtTime(1.0, now);
      } catch {}
    }
  }

  function isAudioBusy() {
    return Boolean((currentAudio && !currentAudio.paused && !currentAudio.ended) || audioQueue.length > 0);
  }

  function scheduleBubbleHide(durationMs = 7000) {
    if (bubbleTimer) clearTimeout(bubbleTimer);
    bubbleTimer = setTimeout(() => {
      if (isAudioBusy()) {
        scheduleBubbleHide(2400);
        return;
      }
      bubble.classList.add('hidden');
    }, durationMs);
  }

  function showBubble(text, showDigestLink = false, durationMs = 7000) {
    if (!text) return;
    bubbleText.textContent = text;
    bubbleActions.classList.toggle('hidden', !showDigestLink);
    bubble.classList.remove('hidden', 'shake');
    if (curExprName === '生气' || curExprName === '鼓腮' || curExprName === '惊讶') {
      void bubble.offsetWidth;
      bubble.classList.add('shake');
    }
    scheduleBubbleHide(durationMs);
  }

  let playToken = 0;

  async function startNextQueuedAudio() {
    if (currentAudio && !currentAudio.paused && !currentAudio.ended) return;
    const next = audioQueue.shift();
    if (!next || !next.url) {
      playingFiller = false;
      return;
    }
    const token = ++playToken;
    try {
      const audio = ensureVoicePlayer();
      if (audioCtx && audioCtx.state === 'suspended') {
        try { await audioCtx.resume(); } catch {}
      }
      const finishChunk = () => {
        if (token !== playToken) return;
        currentAudio = null;
        startNextQueuedAudio();
      };
      audio.onended = finishChunk;
      audio.onerror = finishChunk;
      resetVoiceGainNow();
      audio.pause();
      audio.src = next.url;
      audio.currentTime = 0;
      currentAudio = audio;
      await audio.play();
    } catch {
      if (token !== playToken) return;
      currentAudio = null;
      startNextQueuedAudio();
    }
  }

  function enqueueVoice(url, utteranceId = '', resetQueue = true) {
    if (!url) return;
    if (resetQueue) {
      playToken++;
      audioQueue = [];
      if (currentAudio) {
        currentAudio.onended = null;
        currentAudio.onerror = null;
        try { currentAudio.pause(); } catch {}
        currentAudio = null;
      }
    }
    audioQueue.push({ url, utteranceId });
    startNextQueuedAudio();
  }

  function stopVoice(fadeMs = 0) {
    const token = ++playToken;
    activeUtteranceId = '';
    playingFiller = false;
    audioQueue = [];
    if (fadeStopTimer) { clearTimeout(fadeStopTimer); fadeStopTimer = null; }
    bubble.classList.add('hidden');
    if (bubbleTimer) { clearTimeout(bubbleTimer); bubbleTimer = null; }
    try {
      if (voiceAudio) {
        voiceAudio.onended = null;
        voiceAudio.onerror = null;
        const canFade = (
          fadeMs > 0
          && !voiceAudio.paused
          && !voiceAudio.ended
          && voiceGain
          && audioCtx
          && audioCtx.state === 'running'
        );
        if (canFade) {
          const now = audioCtx.currentTime;
          const durSec = Math.max(0.05, Math.min(0.6, fadeMs / 1000));
          voiceGain.gain.cancelScheduledValues(now);
          voiceGain.gain.setValueAtTime(Math.max(0.001, voiceGain.gain.value || 1.0), now);
          voiceGain.gain.linearRampToValueAtTime(0.0001, now + durSec);
          fadeStopTimer = setTimeout(() => {
            if (token !== playToken) return;
            try {
              voiceAudio.pause();
              voiceAudio.currentTime = 0;
            } catch {}
            currentAudio = null;
            resetVoiceGainNow();
          }, Math.round(durSec * 1000) + 15);
          return;
        }
        voiceAudio.pause();
        voiceAudio.currentTime = 0;
      }
      currentAudio = null;
      resetVoiceGainNow();
    } catch {}
  }

  let toastTimer = null;
  function showGestureToast(text, durationMs = 2400) {
    if (!text || !gestureToast) return;
    gestureToast.textContent = text;
    gestureToast.classList.remove('hidden');
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => gestureToast.classList.add('hidden'), durationMs);
  }

  function updateAirCursor(d) {
    if (!airCursor) return;
    if (!d || !d.active) {
      airCursor.classList.add('hidden');
      return;
    }
    const nx = Math.max(-1, Math.min(1, Number(d.x) || 0));
    const ny = Math.max(-1, Math.min(1, Number(d.y) || 0));
    const z = Math.max(180, Math.min(390, Number(d.z_mm) || 300));
    const leftPct = 50 + nx * 42;
    const topPct = 50 + ny * 38;
    const scale = 1.45 - ((z - 180) / 210) * 0.65;
    airCursor.style.left = `${leftPct.toFixed(1)}%`;
    airCursor.style.top = `${topPct.toFixed(1)}%`;
    airCursor.style.transform = `scale(${scale.toFixed(2)})`;
    airCursor.classList.remove('hidden');
    // 手进入空气层时让刻鱼鱼的目光微微看向你的手
    targetGazeX = nx * 0.85;
    targetGazeY = -ny * 0.75;
  }

  function updateDnd(active, reason = '') {
    dndActive = Boolean(active);
    dndBadge.classList.toggle('hidden', !dndActive);
    dndBadge.textContent = reason ? `免打扰 (${reason})` : '免打扰静默中';
    btnDnd.textContent = dndActive ? '🔕' : '🌙';
  }

  function updateVoiceHalo(state, transcript = '', key = 'F9') {
    if (state === 'listening') {
      listeningTilt = 1;
      voiceHaloText.textContent = `正在听你说话…（松开 ${key} 发送）`;
      voiceHalo.classList.remove('hidden');
      applyMotion('惊讶', 'Nod');
    } else if (state === 'awake') {
      listeningTilt = 0.75;
      voiceHaloText.textContent = '我在听，直接说就好…';
      voiceHalo.classList.remove('hidden');
      applyMotion('微笑', 'Nod');
    } else if (state === 'thinking') {
      listeningTilt = 0.4;
      voiceHaloText.textContent = '听清了，正在思考…';
      voiceHalo.classList.remove('hidden');
    } else if (state === 'speaking') {
      listeningTilt = 0;
      voiceHaloText.textContent = transcript ? `「${transcript.slice(0, 24)}」` : '正在回复…';
      voiceHalo.classList.remove('hidden');
    } else {
      listeningTilt = 0;
      voiceHalo.classList.add('hidden');
    }
  }

  function updateIdentityHud(id) {
    if (!isFullscreen || !hudIdentity || !id) return;
    const st = id.state || 'none';
    const vname = id.active_visitor_name || '';
    const vpol = id.active_visitor_policy || null;
    const attLbl = vpol?.attitude_label ? `·${vpol.attitude_label}` : '';
    if (st === 'owner') {
      hudIdentity.textContent = '👤 主人';
      hudIdentity.className = 'hud-pill ok';
    } else if (st === 'owner_with_visitor') {
      hudIdentity.textContent = vname ? `👥 主人+${vname}${attLbl}` : `👥 主人+访客${attLbl}`;
      hudIdentity.className = 'hud-pill accent';
    } else if (st === 'visitor_only') {
      const allow = Boolean(vpol?.allow_interact);
      hudIdentity.textContent = vname
        ? `${allow ? '👤' : '🔒'} ${vname}${attLbl}`
        : `${allow ? '👤' : '🔒'} 访客${attLbl || '模式'}`;
      hudIdentity.className = allow ? 'hud-pill accent' : 'hud-pill';
    } else if (st === 'unenrolled') {
      hudIdentity.textContent = '👤 待录入主人';
      hudIdentity.className = 'hud-pill';
    } else {
      hudIdentity.textContent = '👤 识别待机';
      hudIdentity.className = 'hud-pill';
    }
  }

  function renderMusicLyricsTick() {
    if (!mediaBar) return;
    if (!musicState.available || !musicState.playing || !musicState.track) return;
    const lines = Array.isArray(musicState.lyrics) ? musicState.lyrics : [];
    if (!lines.length) {
      mediaLyricCur?.classList.add('hidden');
      mediaLyricNext?.classList.add('hidden');
      return;
    }
    const elapsed = musicState.synced_at ? Math.max(0, Date.now() / 1000 - musicState.synced_at) : 0;
    const posMs = (Number(musicState.position || 0) + elapsed) * 1000;
    let idx = -1;
    for (let i = 0; i < lines.length; i++) {
      if (Number(lines[i].startMs || 0) <= posMs) idx = i;
      else break;
    }
    const curText = idx >= 0 ? (lines[idx]?.text || '') : (lines[0]?.text || '');
    const nextText = idx >= 0 ? (lines[idx + 1]?.text || '') : (lines[1]?.text || '');
    if (mediaLyricCur) {
      mediaLyricCur.textContent = curText;
      mediaLyricCur.classList.toggle('hidden', !curText);
    }
    if (mediaLyricNext) {
      mediaLyricNext.textContent = nextText;
      mediaLyricNext.classList.toggle('hidden', !nextText);
    }
  }
  setInterval(renderMusicLyricsTick, 220);

  function updateMusicState(m) {
    if (!m) return;
    musicState = {
      available: Boolean(m.available),
      playing: Boolean(m.playing),
      track: m.track || null,
      position: Number(m.position || 0),
      synced_at: Number(m.synced_at || Date.now() / 1000),
      lyrics: Array.isArray(m.lyrics) ? m.lyrics : [],
      cover_rgb: Array.isArray(m.cover_rgb) && m.cover_rgb.length === 3 ? m.cover_rgb : null,
      cover_url: String(m.cover_url || ''),
    };
    if (!mediaBar || !mediaTitle) return;
    if (musicState.available && musicState.playing && musicState.track) {
      const t = musicState.track;
      mediaTitle.textContent = t.artist ? `${t.title || '未知'} — ${t.artist}` : (t.title || '正在播放');
      if (mediaCover) {
        if (musicState.cover_url) {
          if (mediaCover.dataset.src !== musicState.cover_url) {
            mediaCover.dataset.src = musicState.cover_url;
            mediaCover.src = musicState.cover_url;
          }
          mediaCover.classList.remove('hidden');
        } else {
          mediaCover.classList.add('hidden');
        }
      }
      if (musicState.cover_rgb) {
        const [r, g, b] = musicState.cover_rgb;
        mediaBar.style.setProperty('--music-rgb', `rgba(${r}, ${g}, ${b}, 0.72)`);
        mediaBar.style.setProperty('--music-glow', `rgba(${r}, ${g}, ${b}, 0.34)`);
      }
      mediaBar.classList.remove('hidden');
      renderMusicLyricsTick();
    } else {
      mediaBar.style.removeProperty('--music-rgb');
      mediaBar.style.removeProperty('--music-glow');
      mediaCover?.classList.add('hidden');
      mediaLyricCur?.classList.add('hidden');
      mediaLyricNext?.classList.add('hidden');
      // 无 YesPlayMusic 播放时交回 MPRIS 状态判断
      if (!musicState.available) mediaBar.classList.add('hidden');
      else if (!musicState.playing) mediaBar.classList.add('hidden');
    }
  }

  function updateHud(data) {
    if (!isFullscreen) return;
    if (typeof data.dsh_connected === 'boolean') {
      hudDsh.textContent = data.dsh_connected ? 'DSH 已桥接' : 'DSH 待连';
      hudDsh.className = `hud-pill ${data.dsh_connected ? 'ok' : ''}`;
    }
    if (data.activity) {
      hudAct.textContent = `桌面: ${data.activity.category || 'idle'}`;
      if (!musicState.available || !musicState.playing) {
        const playing = data.activity.media_status === 'Playing' && data.activity.media_display_local;
        if (mediaBar && mediaTitle) {
          if (playing) {
            mediaTitle.textContent = data.activity.media_display_local;
            mediaBar.classList.remove('hidden');
          } else {
            mediaBar.classList.add('hidden');
          }
        }
      }
    }
    if (data.mind) {
      const aff = Math.max(0, Math.min(100, Math.round(data.mind.affection || 0)));
      hudMind.textContent = `刻鱼鱼 · ${data.mind.current_mood || 'calm'} · 好感 ${aff}`;
      if (affectionBar) affectionBar.style.width = `${aff}%`;
    }
  }

  // ---------- 2. 事件总线实时联动 (/ws/events) ----------
  function connectWs() {
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const ws = new WebSocket(`${proto}//${location.host}/ws/events`);
    ws.onmessage = ev => {
      let msg;
      try { msg = JSON.parse(ev.data); } catch { return; }
      const d = msg.data || {};
      if (msg.type === 'snapshot') {
        updateDnd(d.activity?.dnd_active, d.activity?.dnd_reason);
        updateHud(d);
        if (d.music) updateMusicState(d.music);
      } else if (msg.type === 'music.state') {
        updateMusicState(d);
      } else if (msg.type === 'vision.gaze') {
        targetGazeX = Math.max(-1, Math.min(1, Number(d.x) || 0));
        targetGazeY = Math.max(-1, Math.min(1, Number(d.y) || 0));
        const dcm = Number(d.distance_cm || 0);
        if (dcm >= 35 && dcm <= 150) {
          // 裸眼 3D 景深视差：凑近(45cm)->1.10x，正常(72cm)->1.00x，后靠(115cm)->0.91x
          targetParallaxScale = Math.max(0.90, Math.min(1.12, 1.0 + (72 - dcm) * 0.0026));
        } else if (!d.present) {
          targetParallaxScale = 0.98;
        }
        if (isFullscreen && hudVision) {
          const distStr = dcm > 0 ? ` · ${Math.round(dcm)}cm` : '';
          hudVision.textContent = d.present ? `👁 视线跟随中${distStr}` : '👁 巡视待机';
          hudVision.className = `hud-pill ${d.present ? 'ok' : ''}`;
        }
      } else if (msg.type === 'vision.air_hand') {
        updateAirCursor(d);
      } else if (msg.type === 'vision.identity') {
        updateIdentityHud(d);
      } else if (msg.type === 'companion.focus') {
        if (focusBanner && focusText) {
          if (d.active) {
            const rem = Math.max(0, Math.round(Number(d.remaining_sec || 0)));
            const mm = String(Math.floor(rem / 60)).padStart(2, '0');
            const ss = String(rem % 60).padStart(2, '0');
            focusText.textContent = `${d.label || '专注中'} ${mm}:${ss}`;
            focusBanner.classList.remove('hidden');
          } else {
            focusBanner.classList.add('hidden');
          }
        }
      } else if (msg.type === 'pet.nap_mode') {
        napVeil?.classList.toggle('hidden', !d.active);
      } else if (msg.type === 'pet.audition') {
        if (d.toast) showGestureToast(d.toast, 3600);
      } else if (msg.type === 'pet.stop_audio') {
        stopVoice(Number(d.fade_ms || 0));
        if (d.toast) showGestureToast(d.toast);
      } else if (msg.type === 'pet.voice_state') {
        updateVoiceHalo(d.state, d.transcript, d.key || 'F9');
      } else if (msg.type === 'activity.changed') {
        updateDnd(d.dnd_active, d.dnd_reason);
        updateHud({ activity: d });
      } else if (msg.type === 'mind.updated') {
        updateHud({ mind: d });
      } else if (msg.type === 'dsh.connected' || msg.type === 'dsh.disconnected') {
        updateHud({ dsh_connected: msg.type === 'dsh.connected' });
      } else if (msg.type === 'pet.ambient') {
        applyMotion(d.expression, d.motion);
        if (d.toast) showGestureToast(d.toast);
        if (d.mind) updateHud({ mind: d.mind });
      } else if (msg.type === 'pet.speak') {
        const uttId = d.utterance_id || '';
        if (d.track === 'filler') {
          activeUtteranceId = uttId;
          playingFiller = true;
          applyMotion(d.expression || '思考', d.motion || 'Nod', Boolean(d.audio_url));
          showBubble(d.text, false, 15000);
          if (d.audio_url) enqueueVoice(d.audio_url, activeUtteranceId, true);
        } else {
          const keepFillerTail = Boolean(
            playingFiller && uttId && uttId === activeUtteranceId && currentAudio && !currentAudio.paused && !currentAudio.ended
          );
          activeUtteranceId = uttId;
          playingFiller = false;
          applyMotion(d.expression, d.motion, Boolean(d.audio_url));
          if (d.toast) showGestureToast(d.toast);
          showBubble(d.text, d.notification_kind === 'daily_digest', Math.max(6500, (d.text?.length || 20) * 190));
          if (d.audio_url) enqueueVoice(d.audio_url, activeUtteranceId, !keepFillerTail);
          if (d.mind) updateHud({ mind: d.mind });
        }
      } else if (msg.type === 'pet.speak_chunk') {
        const uttId = d.utterance_id || '';
        if (!activeUtteranceId || !uttId || uttId === activeUtteranceId) {
          if (d.full_text && bubbleText) {
            bubbleText.textContent = d.full_text;
            bubble.classList.remove('hidden');
          }
          if (d.audio_url) {
            enqueueVoice(d.audio_url, uttId || activeUtteranceId, false);
          }
          scheduleBubbleHide(Math.max(6500, ((d.full_text || '').length || 20) * 190));
        }
      }
    };
    ws.onclose = () => setTimeout(connectWs, 3000);
  }

  // ---------- 3. 文本对话 & USB 麦按键说话 ----------
  async function sendChat() {
    const text = chatInput.value.trim();
    if (!text) return;
    chatInput.value = '';
    showBubble('我想想…', false, 15000);
    try {
      await fetch('/api/pet/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, with_tts: true }),
      });
    } catch (e) {
      showBubble(`发送失败：${e.message}`, false, 5000);
    }
  }
  btnSend.addEventListener('click', sendChat);
  chatInput.addEventListener('keydown', e => { if (e.key === 'Enter') sendChat(); });

  btnDnd.addEventListener('click', async () => {
    await fetch('/api/pet/dnd', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ enabled: !dndActive }),
    }).catch(() => {});
  });

  let recorder = null;
  let recChunks = [];
  async function startRec() {
    stopVoice(150);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      recChunks = [];
      recorder = new MediaRecorder(stream);
      recorder.ondataavailable = e => { if (e.data.size) recChunks.push(e.data); };
      recorder.onstop = async () => {
        stream.getTracks().forEach(t => t.stop());
        const blob = new Blob(recChunks, { type: 'audio/webm' });
        const fd = new FormData();
        fd.append('file', blob, 'voice.webm');
        showBubble('听清了，正在本地转写…', false, 12000);
        const res = await fetch('/api/pet/voice', { method: 'POST', body: fd });
        if (!res.ok) {
          const j = await res.json().catch(() => ({}));
          showBubble(j.detail || '语音识别服务未启动', false, 5000);
        }
      };
      recorder.start();
      btnMic.classList.add('recording');
    } catch {
      showBubble('无法访问麦克风，请检查系统音频权限。', false, 4000);
    }
  }
  function stopRec() {
    if (recorder && recorder.state !== 'inactive') recorder.stop();
    btnMic.classList.remove('recording');
  }
  btnMic.addEventListener('mousedown', startRec);
  btnMic.addEventListener('mouseup', stopRec);
  btnMic.addEventListener('mouseleave', stopRec);

  initAvatarCanvas();
  connectWs();
})();
