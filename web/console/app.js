(() => {
  const state = {
    data: null,
    selectedBvid: null,
    showingDigest: false,
    settings: null,
  };

  const $ = sel => document.querySelector(sel);
  const $$ = sel => [...document.querySelectorAll(sel)];

  async function api(path, opts = {}) {
    const res = await fetch(path, {
      headers: { 'Content-Type': 'application/json', ...(opts.headers || {}) },
      ...opts,
    });
    const text = await res.text();
    let json = null;
    try { json = JSON.parse(text); } catch {}
    if (!res.ok) throw new Error(json?.detail || text || `HTTP ${res.status}`);
    return json;
  }

  function esc(str) {
    return String(str ?? '').replace(/[&<>"']/g, c => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
    }[c]));
  }

  function fmtDur(sec) {
    const n = Math.max(0, Math.round(Number(sec) || 0));
    const m = Math.floor(n / 60), s = n % 60;
    return m > 0 ? `${m}分${s}秒` : `${s}秒`;
  }

  function setProgress(msg) {
    const el = $('#live-progress');
    if (!msg) { el.classList.add('hidden'); el.textContent = ''; return; }
    el.classList.remove('hidden');
    el.textContent = msg;
  }

  let previewActive = false;
  function startPreview() {
    if (previewActive) return;
    if (document.hidden || !$('#view-settings')?.classList.contains('active')) return;
    previewActive = true;
    const img = $('#vision-preview');
    const depthImg = $('#depth-preview');
    const ts = Date.now();
    if (img) {
      img.onerror = () => {
        if (!previewActive) return;
        setTimeout(() => { if (previewActive) img.src = `/api/pet/vision/preview.mjpg?s=${Date.now()}`; }, 1500);
      };
      img.src = `/api/pet/vision/preview.mjpg?s=${ts}`;
    }
    if (depthImg) {
      depthImg.onerror = () => {
        if (!previewActive) return;
        setTimeout(() => { if (previewActive) depthImg.src = `/api/pet/vision/depth_preview.mjpg?s=${Date.now()}`; }, 1500);
      };
      depthImg.src = `/api/pet/vision/depth_preview.mjpg?s=${ts}`;
    }
  }
  function stopPreview() {
    if (!previewActive) return;
    previewActive = false;
    const img = $('#vision-preview');
    const depthImg = $('#depth-preview');
    if (img) { img.onerror = null; img.removeAttribute('src'); }
    if (depthImg) { depthImg.onerror = null; depthImg.removeAttribute('src'); }
  }
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) stopPreview();
    else if ($('#view-settings')?.classList.contains('active')) startPreview();
  });

  // ---------- Navigation ----------
  $$('.tab[data-tab]').forEach(btn => {
    btn.addEventListener('click', () => {
      $$('.tab[data-tab]').forEach(b => b.classList.remove('active'));
      $$('.view').forEach(v => v.classList.remove('active'));
      btn.classList.add('active');
      $(`#view-${btn.dataset.tab}`).classList.add('active');
      if (btn.dataset.tab === 'settings') { loadSettings(); startPreview(); }
      else { stopPreview(); }
    });
  });

  // ---------- Render Pond ----------
  function renderStatusPills(d) {
    const dsh = $('#pill-dsh');
    dsh.textContent = d.dsh_connected ? 'DSH 已桥接' : 'DSH 未连';
    dsh.className = `pill ${d.dsh_connected ? 'ok' : 'muted'}`;

    const act = $('#pill-activity');
    const a = d.activity || {};
    act.textContent = `桌面: ${a.category || 'idle'}${a.dnd_active ? ' · 免打扰' : ''}`;
    act.className = `pill ${a.dnd_active ? 'warn' : 'muted'}`;

    const mind = $('#pill-mind');
    const m = d.mind || {};
    mind.textContent = `心情: ${m.current_mood || 'calm'} · 好感 ${Math.round(m.affection || 0)}`;
  }

  function renderPondList(d) {
    const digestCard = $('#digest-card');
    if (d.today_digest) {
      digestCard.classList.remove('hidden');
      $('#digest-headline').textContent = d.today_digest.headline;
      $('#digest-meta').textContent = `${d.today_digest.digest_date} · 汇总 ${d.today_digest.video_count} 条视频`;
    } else {
      digestCard.classList.add('hidden');
    }

    const container = $('#pond-days');
    if (!d.days || d.days.length === 0) {
      container.innerHTML = '<div class="hint" style="padding:12px;">鱼塘还是空的。去「订阅管理」选分区或直接输入 BV 号开看吧。</div>';
      return;
    }

    container.innerHTML = d.days.map(day => `
      <div class="day-group">
        <div class="day-header"><span>${esc(day.date)}</span><span>${day.count} 条</span></div>
        ${day.items.map(v => `
          <div class="video-item ${state.selectedBvid === v.bvid && !state.showingDigest ? 'selected' : ''}" data-bvid="${esc(v.bvid)}">
            <div class="video-title">${esc(v.title)}</div>
            <div class="video-meta">
              <span>${esc(v.owner_name || v.bvid)} · ${fmtDur(v.duration_s)}</span>
              <span>${v.audio_kinds?.length ? '🔊' : ''} ${esc(v.status)}</span>
            </div>
          </div>
        `).join('')}
      </div>
    `).join('');

    container.querySelectorAll('.video-item').forEach(el => {
      el.addEventListener('click', () => openVideo(el.dataset.bvid));
    });
  }

  /** 将音频播放进度与逐句 span 绑定，实现「星云紫」音字同步高亮与点击跳听。 */
  function bindAudioSync(sectionEl) {
    const audio = sectionEl.querySelector('audio');
    const spans = [...sectionEl.querySelectorAll('.seg-span')];
    if (!audio || spans.length === 0) return;

    spans.forEach(sp => {
      sp.addEventListener('click', () => {
        const start = Number(sp.dataset.start || 0);
        audio.currentTime = start;
        audio.play().catch(() => {});
      });
    });

    const sync = () => {
      const t = audio.currentTime;
      for (const sp of spans) {
        const s = Number(sp.dataset.start || 0);
        const e = Number(sp.dataset.end || 0);
        sp.classList.toggle('active', t >= s && t < e);
      }
    };
    audio.addEventListener('timeupdate', sync);
    audio.addEventListener('ended', () => spans.forEach(sp => sp.classList.remove('active')));
  }

  function renderTextWithSegments(content, segments) {
    if (Array.isArray(segments) && segments.length > 0) {
      return segments.map(seg =>
        `<span class="seg-span" data-start="${Number(seg.start_s || 0)}" data-end="${Number(seg.end_s || 0)}">${esc(seg.text)}</span>`
      ).join('');
    }
    return esc(content);
  }

  async function openVideo(bvid) {
    state.selectedBvid = bvid;
    state.showingDigest = false;
    if (state.data) renderPondList(state.data);
    const pane = $('#reader-pane');
    pane.innerHTML = '<div class="empty-state">加载中…</div>';
    try {
      const v = await api(`/api/videos/${encodeURIComponent(bvid)}`);
      const order = state.data?.summary_order || ['review', 'video', 'highlight', 'danmaku', 'comment'];
      const labels = state.data?.summary_labels || {
        review: '刻鱼鱼点评', video: '视频内容', highlight: '重点', danmaku: '弹幕', comment: '评论'
      };
      const warnHtml = (v.warnings && v.warnings.length)
        ? `<div class="warning-box">降级提示：${v.warnings.map(esc).join('；')}</div>`
        : '';

      const sectionsHtml = order.map(kind => {
        const item = v.summaries?.[kind];
        if (!item) return '';
        const audioHtml = item.audio_path
          ? `<audio class="summary-audio" controls preload="metadata" src="/api/audio/${encodeURIComponent(item.audio_path)}"></audio>`
          : '';
        return `
          <article class="summary-section ${kind}">
            <div class="summary-head">
              <h3>${esc(labels[kind] || kind)}</h3>
              ${audioHtml}
            </div>
            <div class="summary-text">${renderTextWithSegments(item.content, item.segments)}</div>
          </article>
        `;
      }).join('');

      pane.innerHTML = `
        <div class="reader-header">
          <h2>${esc(v.title)}</h2>
          <div class="reader-meta">
            <span>UP：${esc(v.owner_name || '未知')}</span>
            <span>时长：${fmtDur(v.duration_s)}</span>
            <span>弹幕：${v.danmaku_uniq_cnt}/${v.danmaku_raw_cnt} 去重</span>
            <span>评论：${v.comment_cnt} 条</span>
            <a href="https://www.bilibili.com/video/${encodeURIComponent(v.bvid)}" target="_blank" style="color:#c7abff;">B 站原视频 ↗</a>
          </div>
        </div>
        ${warnHtml}
        ${sectionsHtml || '<div class="empty-state">暂无总结内容。</div>'}
      `;
      pane.querySelectorAll('.summary-section').forEach(bindAudioSync);
    } catch (err) {
      pane.innerHTML = `<div class="empty-state">读取失败：${esc(err.message)}</div>`;
    }
  }

  function openDigest() {
    const d = state.data?.today_digest;
    if (!d) return;
    state.showingDigest = true;
    renderPondList(state.data);
    const pane = $('#reader-pane');
    const audioHtml = d.audio_path
      ? `<audio class="summary-audio" controls preload="metadata" src="/api/audio/${encodeURIComponent(d.audio_path)}"></audio>`
      : '';
    pane.innerHTML = `
      <div class="reader-header">
        <h2>${esc(d.digest_date)} 今日总览日报</h2>
        <div class="reader-meta">
          <span>汇总视频：${d.video_count} 条</span>
          <span>${d.announced_at ? `桌宠已播报于 ${esc(d.announced_at)}` : '待空闲播报'}</span>
        </div>
      </div>
      <article class="summary-section review">
        <div class="summary-head">
          <h3>小鱼今日简报</h3>
          ${audioHtml}
        </div>
        <div class="summary-text" style="font-weight:600;margin-bottom:10px;">${esc(d.headline)}</div>
        <div class="summary-text">${renderTextWithSegments(d.content, d.segments)}</div>
      </article>
    `;
    pane.querySelectorAll('.summary-section').forEach(bindAudioSync);
  }

  // ---------- Subscriptions ----------
  function renderSubscriptions(d) {
    const activeZones = new Map(
      (d.subscriptions || []).filter(s => s.kind === 'zone' && s.enabled).map(s => [String(s.target_id), s])
    );
    const chips = $('#zone-chips');
    chips.innerHTML = (d.zone_presets || []).map(z => {
      const on = activeZones.has(String(z.rid));
      return `<button class="chip ${on ? 'active' : ''}" data-rid="${z.rid}" data-name="${esc(z.name)}">${esc(z.name)} (${z.rid})</button>`;
    }).join('');

    chips.querySelectorAll('.chip').forEach(btn => {
      btn.addEventListener('click', async () => {
        const rid = btn.dataset.rid;
        const existing = activeZones.get(rid);
        if (existing) {
          await api(`/api/subscriptions/${existing.id}`, { method: 'DELETE' });
        } else {
          await api('/api/subscriptions', {
            method: 'POST',
            body: JSON.stringify({ kind: 'zone', target_id: rid, name: btn.dataset.name }),
          });
        }
        await refreshState();
      });
    });

    const list = $('#sub-list');
    const ups = (d.subscriptions || []).filter(s => s.kind === 'up');
    list.innerHTML = ups.length
      ? ups.map(u => `
        <div class="sub-row">
          <span><strong>${esc(u.name)}</strong> (mid: ${esc(u.target_id)}) · 最短 ${fmtDur(u.min_duration_s)}</span>
          <button class="btn ghost" data-del="${u.id}">删除</button>
        </div>
      `).join('')
      : '<div class="hint">尚未关注 UP 主。</div>';
    list.querySelectorAll('[data-del]').forEach(btn => {
      btn.addEventListener('click', async () => {
        await api(`/api/subscriptions/${btn.dataset.del}`, { method: 'DELETE' });
        await refreshState();
      });
    });
  }

  // ---------- Settings ----------
  async function loadSettings() {
    const cfg = await api('/api/settings');
    state.settings = cfg;
    $('#flag-sessdata').textContent = cfg.bilibili?.sessdata_configured ? '已配置' : '未填';
    $('#flag-buvid3').textContent = cfg.bilibili?.buvid3_configured ? '已配置' : '未填';
    $('#flag-bili_jct').textContent = cfg.bilibili?.bili_jct_configured ? '已配置' : '未填';
    $('#flag-oai-key').textContent = cfg.llm?.openai_api_key_configured ? '已配置' : '未填';
    $('#cfg-interval').value = cfg.bilibili?.request_interval_ms ?? 1200;
    $('#cfg-llm-provider').value = cfg.llm?.provider || 'dsh_bridge';
    $('#cfg-oai-url').value = cfg.llm?.openai_base_url || '';
    $('#cfg-oai-model').value = cfg.llm?.openai_model || 'deepseek-chat';
    $('#cfg-daily-time').value = cfg.schedule?.daily_time || '08:00';
    $('#cfg-daily-max').value = cfg.schedule?.daily_max_videos ?? 6;
    $('#cfg-tts-kinds').value = cfg.schedule?.tts_kinds || 'review';
    $('#cfg-persona').checked = cfg.persona?.enabled !== false;

    const h = await api('/api/health');
    $('#health-output').textContent = JSON.stringify(h, null, 2);
    const vis = h.providers?.vision?.meta || {};
    if ($('#vis-gaze')) $('#vis-gaze').checked = vis.gaze_enabled !== false;
    if ($('#vis-ptz-track')) $('#vis-ptz-track').checked = Boolean(vis.ptz_auto_track);
    if ($('#vis-ptz-zoom')) $('#vis-ptz-zoom').checked = vis.ptz_auto_zoom !== false;
    if ($('#vis-a200-aux')) $('#vis-a200-aux').checked = vis.a200_aux_enabled !== false;
    if ($('#vis-a200-depth')) $('#vis-a200-depth').checked = vis.a200_depth_enabled !== false;
    if ($('#vis-mirror')) $('#vis-mirror').checked = vis.mirror_x !== false;
    if ($('#vis-inv-x')) $('#vis-inv-x').checked = Boolean(vis.ptz_invert_x);
    if ($('#vis-inv-y')) $('#vis-inv-y').checked = Boolean(vis.ptz_invert_y);
    if ($('#vis-source') && vis.source_mode) $('#vis-source').value = vis.source_mode;
    if ($('#vis-rotate') && vis.rotate !== undefined) $('#vis-rotate').value = String(vis.rotate);
    if ($('#a200-aux-status') && vis.a200_aux) {
      const a = vis.a200_aux;
      $('#a200-aux-status').textContent = `A200 RGB 副摄：${a.active ? '🟢 并行运行中' : '⚪ 待机'}（桌前人脸=${a.faces}）`;
    }
    if ($('#a200-depth-status') && vis.a200_depth) {
      const dp = vis.a200_depth;
      $('#a200-depth-status').textContent = `A200 红外 3D 结构光：${dp.ok ? `🟣 在线 · 距离 ${dp.distance_cm}cm` : (dp.needs_udev ? '🟡 待授予 USB 权限' : '⚪ 待机')}｜${dp.detail}`;
    }

    try {
      const ps = await api('/api/pet/state');
      const id = ps.identity || vis.identity;
      if (id) {
        if ($('#id-threshold') && id.owner_threshold !== undefined) $('#id-threshold').value = String(id.owner_threshold);
        if ($('#id-privacy-lock')) $('#id-privacy-lock').checked = id.visitor_privacy_lock !== false;
        if ($('#id-ptz-owner-only')) $('#id-ptz-owner-only').checked = id.ptz_owner_only !== false;
        if ($('#id-auto-enrich')) $('#id-auto-enrich').checked = id.auto_enrich !== false;
        if ($('#id-status')) {
          const map = {
            owner: '🟢 已确认：主人本人',
            owner_with_visitor: `🟡 主人 + 访客 (${id.visitor_count || 1}人)`,
            visitor_only: `🔴 仅陌生访客 (${id.visitor_count || 1}人)`,
            unenrolled: '⚪ 尚未录入主人特征',
            unknown: '🟡 识别中 / 侧脸',
            none: '⚪ 画面无人',
          };
          const stTxt = map[id.state] || id.state;
          $('#id-status').textContent = `${stTxt} · 特征样本=${id.samples || 0}条 · 实时分=${id.best_score ?? 0} · 模型=${id.model || '未就绪'}`;
        }
        if ($('#reid-status') && id.reid) {
          const r = id.reid;
          $('#reid-status').textContent = `背身衣着 ReID：${r.model} · 当天主人外观样本=${r.owner_outfit_samples} · 追踪中(主人=${r.owner_tracks}, 访客=${r.visitor_tracks})${r.owner_back_tracking ? ' · 🟣 背身锁定中' : ''}`;
        }
        renderVisitorProfiles(id);
      }
      const vp = ps.voiceprint;
      if (vp) {
        if ($('#vp-threshold') && vp.threshold !== undefined) $('#vp-threshold').value = String(vp.threshold);
        if ($('#vp-owner-only')) $('#vp-owner-only').checked = Boolean(vp.enforce_owner_only);
        if ($('#vp-status')) {
          const spMap = { owner: '🟢 主人声纹', visitor: '🔴 非主人声音', unenrolled: '⚪ 尚未录入声纹', none: '⚪ 待机' };
          $('#vp-status').textContent = `${spMap[vp.last_speaker] || vp.last_speaker} · 样本=${vp.samples || 0}句 · 上次分=${vp.last_score ?? 0} · 模型=${vp.model || '未就绪'}`;
        }
      }
      const w = ps.wake;
      if (w) {
        if ($('#wake-enabled')) $('#wake-enabled').checked = Boolean(w.enabled);
        if ($('#wake-keywords') && Array.isArray(w.keywords)) $('#wake-keywords').value = w.keywords.join(', ');
        if ($('#wake-rms') && w.rms_threshold !== undefined) $('#wake-rms').value = String(Math.round(w.rms_threshold));
        if ($('#wake-status')) {
          const stateTxt = !w.enabled ? '已关闭' : (w.awake ? `🟣 对话窗口中 (${w.followup_remaining_s}s)` : (w.listening ? '🟢 监听中' : '🟡 等待麦克风'));
          $('#wake-status').textContent = `${stateTxt} · 实时音量 RMS=${w.live_rms} · 麦=${w.mic_target}${w.last_transcript ? ` · 上次听到「${w.last_transcript}」` : ''}`;
        }
      }
      const circ = ps.circadian;
      if (circ) {
        if ($('#circ-mode') && circ.mode) $('#circ-mode').value = circ.mode;
        if ($('#circ-sleep-gap') && circ.sleep_gap_hours !== undefined) $('#circ-sleep-gap').value = String(circ.sleep_gap_hours);
        if ($('#circ-fatigue') && circ.fatigue_awake_hours !== undefined) $('#circ-fatigue').value = String(circ.fatigue_awake_hours);
        if ($('#circ-status')) {
          $('#circ-status').textContent =
            `当前阶段：${circ.phase_cn}（本轮已清醒 ${circ.awake_hours} 小时）· 节律画像：${circ.pattern_label} · 推定休息窗：${circ.learned_sleep_window}`;
        }
        const barsEl = $('#circ-bars');
        if (barsEl && Array.isArray(circ.hourly_activity)) {
          const nowHr = new Date().getHours();
          barsEl.innerHTML = circ.hourly_activity.map((v, hr) => {
            const hPct = Math.max(8, Math.round(Number(v || 0) * 100));
            const bg = hr === nowHr ? '#c4b5fd' : (v > 0.15 ? '#7c3aed' : 'rgba(148,163,184,0.22)');
            return `<div title="${String(hr).padStart(2, '0')}:00 活跃度 ${Math.round(v * 100)}%" style="height:${hPct}%;background:${bg};border-radius:3px;"></div>`;
          }).join('');
        }
      }
      const foc = ps.focus;
      if (foc && $('#focus-status')) {
        if (foc.active) {
          const mm = String(Math.floor(foc.remaining_sec / 60)).padStart(2, '0');
          const ss = String(foc.remaining_sec % 60).padStart(2, '0');
          $('#focus-status').textContent = `🟣 ${foc.label}进行中 · 剩余 ${mm}:${ss}`;
        } else {
          $('#focus-status').textContent = '当前未在专注倒计时';
        }
      }
      const rems = ps.reminders || [];
      const remEl = $('#rem-list');
      if (remEl) {
        if (!rems.length) {
          remEl.innerHTML = '<div class="hint" style="font-size:12px;">暂无待办定时提醒</div>';
        } else {
          remEl.innerHTML = rems.map(r => `
            <div class="sub-item">
              <span><strong>${esc(r.fire_at.replace('T', ' ').slice(0, 16))}</strong> · ${esc(r.text)}</span>
              <button class="btn ghost" data-del-rem="${r.id}">取消</button>
            </div>
          `).join('');
          remEl.querySelectorAll('[data-del-rem]').forEach(btn => {
            btn.addEventListener('click', async () => {
              await api(`/api/pet/reminders/${btn.dataset.delRem}`, { method: 'DELETE' });
              await loadSettings();
            });
          });
        }
      }
    } catch {}
  }

  // ---------- Actions ----------
  $('#btn-refresh').addEventListener('click', () => refreshState());
  $('#digest-card').addEventListener('click', () => openDigest());

  $('#btn-fish').addEventListener('click', async () => {
    setProgress('已入队开渔任务…');
    try {
      await api('/api/fish', { method: 'POST', body: JSON.stringify({}) });
    } catch (e) { setProgress(`失败：${e.message}`); }
  });

  $('#btn-watch').addEventListener('click', async () => {
    const val = $('#input-bvid').value.trim();
    if (!val) return;
    setProgress(`正在把 ${val} 加入任务队列…`);
    try {
      const res = await api('/api/watch', { method: 'POST', body: JSON.stringify({ bvid: val }) });
      $('#input-bvid').value = '';
      setProgress(`已入队：${res.bvid}`);
    } catch (e) { setProgress(`失败：${e.message}`); }
  });

  $('#btn-digest').addEventListener('click', async () => {
    setProgress('正在聚合今日总览日报…');
    try {
      await api('/api/digests/generate', { method: 'POST', body: JSON.stringify({}) });
      await refreshState();
      openDigest();
      setProgress('');
    } catch (e) { setProgress(`生成失败：${e.message}`); }
  });

  $('#btn-add-up').addEventListener('click', async () => {
    const mid = $('#up-mid').value.trim();
    const name = $('#up-name').value.trim();
    const minDur = Number($('#up-mindur').value || 0);
    if (!mid) return;
    await api('/api/subscriptions', {
      method: 'POST',
      body: JSON.stringify({ kind: 'up', target_id: mid, name, min_duration_s: minDur }),
    });
    $('#up-mid').value = '';
    $('#up-name').value = '';
    await refreshState();
  });

  $('#btn-save-cfg').addEventListener('click', async () => {
    const payload = {
      persona: { enabled: $('#cfg-persona').checked },
      bilibili: {
        sessdata: $('#cfg-sessdata').value,
        buvid3: $('#cfg-buvid3').value,
        bili_jct: $('#cfg-bili_jct').value,
        request_interval_ms: Number($('#cfg-interval').value || 1200),
      },
      llm: {
        provider: $('#cfg-llm-provider').value,
        openai_base_url: $('#cfg-oai-url').value.trim(),
        openai_api_key: $('#cfg-oai-key').value,
        openai_model: $('#cfg-oai-model').value.trim(),
      },
      schedule: {
        daily_time: $('#cfg-daily-time').value.trim() || '08:00',
        daily_max_videos: Number($('#cfg-daily-max').value || 6),
        tts_kinds: $('#cfg-tts-kinds').value,
      },
    };
    await api('/api/settings', { method: 'POST', body: JSON.stringify(payload) });
    ['#cfg-sessdata', '#cfg-buvid3', '#cfg-bili_jct', '#cfg-oai-key'].forEach(id => { $(id).value = ''; });
    await loadSettings();
    $('#health-output').textContent = '设置已保存（留空的密钥/Cookie 保持原值不变）。\n' + $('#health-output').textContent;
  });

  $('#btn-ptz-scan')?.addEventListener('click', async () => {
    $('#health-output').textContent = '云台正在缓慢巡视寻找你的位置…';
    try {
      const res = await api('/api/pet/ptz/scan', { method: 'POST', body: '{}' });
      $('#health-output').textContent = JSON.stringify(res, null, 2);
      if (res.found && $('#vis-ptz-track')) $('#vis-ptz-track').checked = true;
    } catch (e) {
      $('#health-output').textContent = `巡视找人失败：${e.message}`;
    }
  });

  $$('[data-ptz]').forEach(btn => {
    btn.addEventListener('click', async () => {
      try {
        const res = await api('/api/pet/ptz', {
          method: 'POST',
          body: JSON.stringify({ direction: btn.dataset.ptz, speed: 8, duration_s: 0.45 }),
        });
        $('#health-output').textContent = `云台指令 [${btn.dataset.ptz}] -> ${res.ok ? '成功' : '失败'}\n` + JSON.stringify(res.ptz, null, 2);
      } catch (e) {
        $('#health-output').textContent = `云台控制失败：${e.message}`;
      }
    });
  });

  ['#vis-gaze', '#vis-ptz-track', '#vis-ptz-zoom', '#vis-a200-aux', '#vis-a200-depth', '#vis-mirror', '#vis-inv-x', '#vis-inv-y', '#vis-source', '#vis-rotate'].forEach(sel => {
    const el = $(sel);
    if (!el) return;
    el.addEventListener('change', async () => {
      try {
        const res = await api('/api/pet/vision/options', {
          method: 'POST',
          body: JSON.stringify({
            gaze_enabled: $('#vis-gaze').checked,
            ptz_auto_track: $('#vis-ptz-track').checked,
            ptz_auto_zoom: $('#vis-ptz-zoom')?.checked ?? true,
            a200_aux_enabled: $('#vis-a200-aux')?.checked ?? true,
            a200_depth_enabled: $('#vis-a200-depth')?.checked ?? true,
            mirror_x: $('#vis-mirror').checked,
            ptz_invert_x: $('#vis-inv-x').checked,
            ptz_invert_y: $('#vis-inv-y').checked,
            source_mode: $('#vis-source').value,
            rotate: Number($('#vis-rotate').value || 0),
          }),
        });
        $('#health-output').textContent = JSON.stringify(res.vision, null, 2);
      } catch (e) {
        $('#health-output').textContent = `更新视觉选项失败：${e.message}`;
      }
    });
  });

  async function saveWakeOptions() {
    try {
      const kws = ($('#wake-keywords')?.value || '').split(/[,，、\s]+/).map(s => s.trim()).filter(Boolean);
      const res = await api('/api/pet/wake/options', {
        method: 'POST',
        body: JSON.stringify({
          enabled: $('#wake-enabled')?.checked ?? true,
          keywords: kws.length ? kws : ['刻鱼鱼', '刻鱼鱼', '小鱼'],
          rms_threshold: Number($('#wake-rms')?.value || 95),
        }),
      });
      $('#health-output').textContent = JSON.stringify(res.wake, null, 2);
      await loadSettings();
    } catch (e) {
      $('#health-output').textContent = `更新关键词唤醒失败：${e.message}`;
    }
  }
  $('#btn-save-wake')?.addEventListener('click', saveWakeOptions);
  $('#wake-enabled')?.addEventListener('change', saveWakeOptions);

  async function saveIdentityOptions() {
    try {
      const res = await api('/api/pet/identity/options', {
        method: 'POST',
        body: JSON.stringify({
          owner_threshold: Number($('#id-threshold')?.value || 0.42),
          visitor_privacy_lock: $('#id-privacy-lock')?.checked ?? true,
          ptz_owner_only: $('#id-ptz-owner-only')?.checked ?? true,
          auto_enrich_faces: $('#id-auto-enrich')?.checked ?? true,
        }),
      });
      $('#health-output').textContent = JSON.stringify(res.identity, null, 2);
      await loadSettings();
    } catch (e) {
      $('#health-output').textContent = `更新身份设置失败：${e.message}`;
    }
  }
  $('#id-threshold')?.addEventListener('change', saveIdentityOptions);
  $('#id-privacy-lock')?.addEventListener('change', saveIdentityOptions);
  $('#id-ptz-owner-only')?.addEventListener('change', saveIdentityOptions);
  $('#id-auto-enrich')?.addEventListener('change', saveIdentityOptions);

  async function saveVoiceprintOptions() {
    try {
      const res = await api('/api/pet/voiceprint/options', {
        method: 'POST',
        body: JSON.stringify({
          threshold: Number($('#vp-threshold')?.value || 0.48),
          enforce_owner_only: $('#vp-owner-only')?.checked ?? false,
        }),
      });
      $('#health-output').textContent = JSON.stringify(res.voiceprint, null, 2);
      await loadSettings();
    } catch (e) {
      $('#health-output').textContent = `更新声纹设置失败：${e.message}`;
    }
  }
  $('#vp-threshold')?.addEventListener('change', saveVoiceprintOptions);
  $('#vp-owner-only')?.addEventListener('change', saveVoiceprintOptions);

  $('#btn-vp-enroll')?.addEventListener('click', async () => {
    $('#health-output').textContent = '🎙 正在录制 3.5 秒主人声纹，请立即正常开口说话（例如：「刻鱼鱼，我是主人，以后只听我的」）…';
    try {
      const res = await api('/api/pet/voiceprint/enroll_live', { method: 'POST', body: JSON.stringify({ duration_s: 3.5 }) });
      $('#health-output').textContent = `${res.message}${res.transcript ? `\n识别内容：「${res.transcript}」` : ''}\n` + JSON.stringify(res.voiceprint, null, 2);
      await loadSettings();
    } catch (e) {
      $('#health-output').textContent = `声纹录入失败：${e.message}`;
    }
  });

  $('#btn-vp-clear')?.addEventListener('click', async () => {
    try {
      const res = await api('/api/pet/voiceprint/clear', { method: 'POST', body: '{}' });
      $('#health-output').textContent = `${res.message}\n` + JSON.stringify(res.voiceprint, null, 2);
      await loadSettings();
    } catch (e) {
      $('#health-output').textContent = `清空声纹失败：${e.message}`;
    }
  });

  $('#btn-id-enroll')?.addEventListener('click', async () => {
    $('#health-output').textContent = '📸 正在连拍录入主人特征（约 4 秒），请正对镜头并轻微左右转头…';
    try {
      const res = await api('/api/pet/identity/enroll', { method: 'POST', body: JSON.stringify({ burst: 8, force_single: false }) });
      $('#health-output').textContent = `${res.message}\n` + JSON.stringify(res.identity, null, 2);
      await loadSettings();
    } catch (e) {
      $('#health-output').textContent = `录入失败：${e.message}`;
    }
  });

  $('#btn-id-append')?.addEventListener('click', async () => {
    $('#health-output').textContent = '➕ 正在追加当前角度主人特征…';
    try {
      const res = await api('/api/pet/identity/enroll', { method: 'POST', body: JSON.stringify({ burst: 1, force_single: true }) });
      $('#health-output').textContent = `${res.message}\n` + JSON.stringify(res.identity, null, 2);
      await loadSettings();
    } catch (e) {
      $('#health-output').textContent = `追加失败：${e.message}`;
    }
  });

  function renderVisitorProfiles(id) {
    const dp = id.default_visitor_policy;
    if (dp) {
      if ($('#vdef-attitude')) $('#vdef-attitude').value = dp.attitude || 'polite';
      if ($('#vdef-greeting') && document.activeElement !== $('#vdef-greeting')) $('#vdef-greeting').value = dp.greeting || '';
      if ($('#vdef-note') && document.activeElement !== $('#vdef-note')) $('#vdef-note').value = dp.note || '';
      if ($('#vdef-allow')) $('#vdef-allow').checked = Boolean(dp.allow_interact);
    }
    const listEl = $('#visitor-list');
    if (!listEl) return;
    const visitors = id.visitors || [];
    const activeId = id.active_visitor_id || '';
    if (!visitors.length) {
      listEl.innerHTML = '<div class="hint" style="font-size:12px;">尚未添加具名访客（未建档访客自动使用上方「全局默认态度」）。</div>';
      return;
    }
    const attOpts = [
      ['warm', '热情友好'],
      ['polite', '礼貌克制'],
      ['aloof', '高冷警戒'],
      ['tsundere', '护主傲娇'],
      ['silent', '完全静默'],
    ];
    listEl.innerHTML = visitors.map(v => {
      const optsHtml = attOpts.map(([k, lbl]) => `<option value="${k}" ${v.attitude === k ? 'selected' : ''}>${lbl}</option>`).join('');
      const liveBadge = activeId === v.id ? ' <span class="tag ok">🟢 在场</span>' : '';
      return `
        <div class="sub-item" data-vid="${esc(v.id)}" style="flex-direction:column;align-items:stretch;gap:8px;padding:10px;">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
            <div>
              <strong>${esc(v.name)}</strong>${liveBadge}
              <span class="hint" style="font-size:12px;margin-left:6px;">人脸特征 ${v.samples} 条</span>
            </div>
            <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
              <select class="v-att" style="width:auto;padding:4px 8px;">${optsHtml}</select>
              <label class="checkbox-row" style="font-size:12px;"><input class="v-allow" type="checkbox" ${v.allow_interact ? 'checked' : ''} /> 允许互动</label>
              <button class="btn primary v-upload">🖼 上传照片</button>
              <input class="v-file" type="file" accept="image/*" multiple style="display:none;" />
              <button class="btn v-enroll">📸 镜头抓拍</button>
              <button class="btn v-save">💾 保存</button>
              <button class="btn ghost v-del">🗑 删除</button>
            </div>
          </div>
          <div class="row-2" style="gap:8px;">
            <input class="v-note" type="text" value="${esc(v.note || '')}" placeholder="专属叮嘱（注入刻鱼鱼对话心智）" />
            <input class="v-greet" type="text" value="${esc(v.greeting || '')}" placeholder="见到 TA 的专属招呼词（可选）" />
          </div>
        </div>
      `;
    }).join('');

    listEl.querySelectorAll('[data-vid]').forEach(row => {
      const vid = row.dataset.vid;
      const saveRow = async () => {
        try {
          const res = await api(`/api/pet/visitors/${vid}`, {
            method: 'PUT',
            body: JSON.stringify({
              attitude: row.querySelector('.v-att').value,
              allow_interact: row.querySelector('.v-allow').checked,
              note: row.querySelector('.v-note').value,
              greeting: row.querySelector('.v-greet').value,
            }),
          });
          $('#health-output').textContent = `已更新访客「${res.visitor.name}」态度 -> ${res.visitor.attitude_label}\n` + JSON.stringify(res.visitor, null, 2);
          await loadSettings();
        } catch (e) {
          $('#health-output').textContent = `保存访客失败：${e.message}`;
        }
      };
      row.querySelector('.v-save')?.addEventListener('click', saveRow);
      row.querySelector('.v-att')?.addEventListener('change', saveRow);
      row.querySelector('.v-allow')?.addEventListener('change', saveRow);
      const fileInp = row.querySelector('.v-file');
      row.querySelector('.v-upload')?.addEventListener('click', () => fileInp?.click());
      fileInp?.addEventListener('change', async () => {
        const files = Array.from(fileInp.files || []);
        if (!files.length) return;
        const msgs = [];
        for (const f of files) {
          const fd = new FormData();
          fd.append('file', f);
          $('#health-output').textContent = `🖼 正在从照片「${f.name}」提取人脸特征（原图不落盘）…`;
          try {
            const resp = await fetch(`/api/pet/visitors/${vid}/upload_photo`, { method: 'POST', body: fd });
            const res = await resp.json();
            msgs.push(`${f.name}: ${res.message || res.detail || (res.ok ? '成功' : '失败')}`);
          } catch (e) {
            msgs.push(`${f.name}: 上传失败 ${e.message}`);
          }
        }
        fileInp.value = '';
        $('#health-output').textContent = msgs.join('\n');
        await loadSettings();
      });
      row.querySelector('.v-enroll')?.addEventListener('click', async () => {
        $('#health-output').textContent = '📸 正在为该访客连拍录入 6 帧人脸特征（若主人在旁边会自动排除主人人脸），请让访客面向镜头并轻微转头…';
        try {
          const res = await api(`/api/pet/visitors/${vid}/enroll`, { method: 'POST', body: JSON.stringify({ burst: 6, force_single: false }) });
          $('#health-output').textContent = `${res.message}\n` + JSON.stringify(res.visitor || res, null, 2);
          await loadSettings();
        } catch (e) {
          $('#health-output').textContent = `录入访客人脸失败：${e.message}`;
        }
      });
      row.querySelector('.v-del')?.addEventListener('click', async () => {
        try {
          await api(`/api/pet/visitors/${vid}`, { method: 'DELETE' });
          $('#health-output').textContent = '已删除访客档案。';
          await loadSettings();
        } catch (e) {
          $('#health-output').textContent = `删除访客失败：${e.message}`;
        }
      });
    });

    // 渲染无感抓拍到的最近未知访客（事后一键认领）
    const unkEl = $('#unknown-visitor-list');
    if (unkEl) {
      const unknowns = id.unknown_visitors || [];
      if (!unknowns.length) {
        unkEl.innerHTML = '<div class="hint" style="font-size:12px;">暂无待认领的未知来客（当有人经过镜头且未匹配主人/已有访客时会自动出现在这里）。</div>';
      } else {
        const existingOpts = visitors.map(v => `<option value="${esc(v.id)}">合并到：${esc(v.name)}</option>`).join('');
        unkEl.innerHTML = unknowns.map(u => {
          const tStr = u.last_seen ? new Date(u.last_seen * 1000).toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit' }) : '';
          const imgHtml = u.thumb_b64
            ? `<img src="data:image/jpeg;base64,${u.thumb_b64}" alt="未知访客" style="width:56px;height:56px;border-radius:8px;object-fit:cover;border:1px solid var(--border);flex-shrink:0;" />`
            : `<div style="width:56px;height:56px;border-radius:8px;background:#1d1f2e;display:flex;align-items:center;justify-content:center;font-size:20px;flex-shrink:0;">👤</div>`;
          const optsHtml = attOpts.map(([k, lbl]) => `<option value="${k}" ${k === 'polite' ? 'selected' : ''}>${lbl}</option>`).join('');
          return `
            <div class="sub-item" data-uid="${esc(u.id)}" style="gap:10px;align-items:center;flex-wrap:wrap;padding:8px;">
              ${imgHtml}
              <div style="flex:1;min-width:220px;display:flex;flex-direction:column;gap:6px;">
                <div class="hint" style="font-size:12px;">最近出现 ${tStr} · 共拍到 ${u.seen_count} 次（已自动采样 ${u.samples} 帧）</div>
                <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
                  <input class="u-name" type="text" placeholder="给 TA 起个称呼…" style="max-width:140px;" />
                  <select class="u-att" style="width:auto;padding:4px 8px;">${optsHtml}</select>
                  <button class="btn primary u-claim-new">✅ 认领建档</button>
                  ${existingOpts ? `<select class="u-merge-sel" style="width:auto;padding:4px 8px;"><option value="">或合并到已有…</option>${existingOpts}</select>` : ''}
                  <button class="btn ghost u-dismiss">✕ 忽略</button>
                </div>
              </div>
            </div>
          `;
        }).join('');

        unkEl.querySelectorAll('[data-uid]').forEach(row => {
          const uid = row.dataset.uid;
          row.querySelector('.u-claim-new')?.addEventListener('click', async () => {
            const name = (row.querySelector('.u-name')?.value || '').trim();
            if (!name) {
              $('#health-output').textContent = '请先给这位访客输入一个称呼再认领。';
              return;
            }
            const att = row.querySelector('.u-att')?.value || 'polite';
            try {
              const res = await api(`/api/pet/visitors/unknowns/${uid}/claim`, {
                method: 'POST',
                body: JSON.stringify({ name, attitude: att }),
              });
              $('#health-output').textContent = res.message;
              await loadSettings();
            } catch (e) {
              $('#health-output').textContent = `认领失败：${e.message}`;
            }
          });
          row.querySelector('.u-merge-sel')?.addEventListener('change', async (ev) => {
            const targetId = ev.target.value;
            if (!targetId) return;
            try {
              const res = await api(`/api/pet/visitors/unknowns/${uid}/claim`, {
                method: 'POST',
                body: JSON.stringify({ target_visitor_id: targetId }),
              });
              $('#health-output').textContent = res.message;
              await loadSettings();
            } catch (e) {
              $('#health-output').textContent = `合并失败：${e.message}`;
            }
          });
          row.querySelector('.u-dismiss')?.addEventListener('click', async () => {
            await api(`/api/pet/visitors/unknowns/${uid}`, { method: 'DELETE' });
            await loadSettings();
          });
        });
      }
    }
  }

  $('#btn-clear-unknowns')?.addEventListener('click', async () => {
    try {
      const res = await api('/api/pet/visitors/unknowns/clear', { method: 'POST', body: '{}' });
      $('#health-output').textContent = `已清空 ${res.cleared} 条待认领陌生访客记录。`;
      await loadSettings();
    } catch (e) {
      $('#health-output').textContent = `清空失败：${e.message}`;
    }
  });

  $('#btn-save-vdef')?.addEventListener('click', async () => {
    try {
      const res = await api('/api/pet/visitors/default', {
        method: 'POST',
        body: JSON.stringify({
          attitude: $('#vdef-attitude')?.value || 'polite',
          greeting: $('#vdef-greeting')?.value || '',
          note: $('#vdef-note')?.value || '',
          allow_interact: $('#vdef-allow')?.checked ?? false,
        }),
      });
      $('#health-output').textContent = `已保存所有陌生访客默认态度 -> ${res.default_policy.attitude_label}\n` + JSON.stringify(res.default_policy, null, 2);
      await loadSettings();
    } catch (e) {
      $('#health-output').textContent = `保存默认访客态度失败：${e.message}`;
    }
  });

  $('#btn-add-visitor')?.addEventListener('click', async () => {
    const name = ($('#vnew-name')?.value || '').trim();
    if (!name) {
      $('#health-output').textContent = '请先填写访客称呼/昵称。';
      return;
    }
    try {
      const res = await api('/api/pet/visitors', {
        method: 'POST',
        body: JSON.stringify({
          name,
          attitude: $('#vnew-attitude')?.value || 'polite',
          note: $('#vnew-note')?.value || '',
          greeting: $('#vnew-greeting')?.value || '',
          allow_interact: $('#vnew-allow')?.checked ?? false,
        }),
      });
      $('#vnew-name').value = '';
      $('#vnew-note').value = '';
      $('#vnew-greeting').value = '';
      $('#vnew-allow').checked = false;
      $('#health-output').textContent = `已新增访客「${res.visitor.name}」（${res.visitor.attitude_label}），可点击右侧「📸 录人脸」绑定 TA 的长相。\n` + JSON.stringify(res.visitor, null, 2);
      await loadSettings();
    } catch (e) {
      $('#health-output').textContent = `新增访客失败：${e.message}`;
    }
  });

  $('#btn-id-clear')?.addEventListener('click', async () => {
    try {
      const res = await api('/api/pet/identity/clear', { method: 'POST', body: '{}' });
      $('#health-output').textContent = `${res.message}\n` + JSON.stringify(res.identity, null, 2);
      await loadSettings();
    } catch (e) {
      $('#health-output').textContent = `清空失败：${e.message}`;
    }
  });

  async function saveCircadianOptions() {
    try {
      const res = await api('/api/pet/circadian/options', {
        method: 'POST',
        body: JSON.stringify({
          mode: $('#circ-mode')?.value || 'adaptive',
          sleep_gap_hours: Number($('#circ-sleep-gap')?.value || 4.5),
          fatigue_awake_hours: Number($('#circ-fatigue')?.value || 15),
        }),
      });
      $('#health-output').textContent = JSON.stringify(res.circadian, null, 2);
      await loadSettings();
    } catch (e) {
      $('#health-output').textContent = `更新自适应作息失败：${e.message}`;
    }
  }
  $('#circ-mode')?.addEventListener('change', saveCircadianOptions);
  $('#circ-sleep-gap')?.addEventListener('change', saveCircadianOptions);
  $('#circ-fatigue')?.addEventListener('change', saveCircadianOptions);

  function renderAuditionStatus(st) {
    const el = $('#audition-status');
    const btnStart = $('#btn-audition-start');
    if (!el || !st) return;
    if (st.running) {
      const keyPart = st.current_key ? `[${st.index}/${st.total}] ${st.current_key} (${st.current_emotion || 'calm'})：${st.current_text || ''}` : `准备播放（共 ${st.total} 条）…`;
      el.textContent = `🔒 测试播放中（已屏蔽全部手势）· ${keyPart}`;
      if (btnStart) btnStart.textContent = '🔄 重新开始测试';
    } else {
      const total = st.pool_total || 101;
      el.textContent = `当前未在语音测试（语音池共 ${total} 条），手势交互正常。`;
      if (btnStart) btnStart.textContent = '🔊 开始全语音测试（屏蔽手势）';
    }
  }

  async function loadAuditionStatus() {
    try {
      const res = await api('/api/pet/voice_pool/audition');
      if (res?.audition) renderAuditionStatus(res.audition);
    } catch {}
  }

  $('#btn-audition-start')?.addEventListener('click', async () => {
    const emotion = $('#audition-emotion')?.value || 'all';
    try {
      const res = await api('/api/pet/voice_pool/audition/start', {
        method: 'POST',
        body: JSON.stringify({ emotion, gap_sec: 0.65 }),
      });
      if (res?.audition) renderAuditionStatus(res.audition);
      $('#health-output').textContent = `已启动全语音合成效果测试（范围=${emotion}，播放期间自动无视所有手势）`;
    } catch (e) {
      $('#health-output').textContent = `启动语音测试失败：${e.message}`;
    }
  });

  $('#btn-audition-stop')?.addEventListener('click', async () => {
    try {
      const res = await api('/api/pet/voice_pool/audition/stop', { method: 'POST', body: '{}' });
      if (res?.audition) renderAuditionStatus(res.audition);
      $('#health-output').textContent = '已停止全语音合成效果测试，手势交互已恢复。';
    } catch (e) {
      $('#health-output').textContent = `停止语音测试失败：${e.message}`;
    }
  });

  $$('[data-expr]').forEach(btn => {
    btn.addEventListener('click', async () => {
      const expr = btn.dataset.expr;
      try {
        await api('/api/pet/expression', { method: 'POST', body: JSON.stringify({ expression: expr, motion: expr === '鼓腮' || expr === '生气' || expr === '害羞' ? 'Shake' : 'Nod' }) });
        $('#health-output').textContent = `已切换副屏刻鱼鱼表情 -> ${expr}`;
      } catch (e) {
        $('#health-output').textContent = `切换表情失败：${e.message}`;
      }
    });
  });

  $('#btn-focus-25')?.addEventListener('click', async () => {
    await api('/api/pet/focus', { method: 'POST', body: JSON.stringify({ action: 'start', minutes: 25 }) });
    await loadSettings();
  });
  $('#btn-focus-45')?.addEventListener('click', async () => {
    await api('/api/pet/focus', { method: 'POST', body: JSON.stringify({ action: 'start', minutes: 45 }) });
    await loadSettings();
  });
  $('#btn-focus-stop')?.addEventListener('click', async () => {
    await api('/api/pet/focus', { method: 'POST', body: JSON.stringify({ action: 'stop' }) });
    await loadSettings();
  });
  $('#btn-add-rem')?.addEventListener('click', async () => {
    const text = ($('#rem-text')?.value || '').trim();
    const mins = Number($('#rem-mins')?.value || 20);
    if (!text) return;
    await api('/api/pet/reminders', { method: 'POST', body: JSON.stringify({ text, minutes_from_now: mins }) });
    $('#rem-text').value = '';
    await loadSettings();
  });

  $$('[data-test]').forEach(btn => {
    btn.addEventListener('click', async () => {
      const target = btn.dataset.test;
      $('#health-output').textContent = `正在检测 ${target}…`;
      try {
        const res = await api(`/api/test/${target}`, { method: 'POST' });
        $('#health-output').textContent = JSON.stringify(res, null, 2);
      } catch (e) {
        $('#health-output').textContent = `检测失败：${e.message}`;
      }
    });
  });

  // ---------- Live WebSocket Event Bus ----------
  function connectWs() {
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const ws = new WebSocket(`${proto}//${location.host}/ws/events`);
    ws.onmessage = ev => {
      let msg;
      try { msg = JSON.parse(ev.data); } catch { return; }
      if (msg.type === 'bili.progress') {
        setProgress(`[${msg.data.stage}] ${msg.data.message}`);
      } else if (msg.type === 'bili.video_done' || msg.type === 'digest.ready' || msg.type === 'bili.round_done') {
        setProgress('');
        refreshState();
      } else if (msg.type === 'bili.cookie_expired') {
        setProgress(`⚠️ ${msg.data.message}`);
      } else if (msg.type === 'pet.audition') {
        renderAuditionStatus(msg.data);
      } else if (msg.type === 'dsh.connected' || msg.type === 'dsh.disconnected' || msg.type === 'activity.changed' || msg.type === 'mind.updated') {
        refreshState(false);
      }
    };
    ws.onclose = () => setTimeout(connectWs, 3000);
  }

  async function refreshState(autoOpen = true) {
    const d = await api('/api/state');
    state.data = d;
    renderStatusPills(d);
    renderPondList(d);
    renderSubscriptions(d);
    if (autoOpen && !state.selectedBvid && !state.showingDigest) {
      if (d.videos?.length) openVideo(d.videos[0].bvid);
      else if (d.today_digest) openDigest();
    }
  }

  refreshState().catch(err => setProgress(`加载失败：${err.message}`));
  loadAuditionStatus();
  connectWs();
})();
