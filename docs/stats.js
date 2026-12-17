// Estatística aplicada para a página do atleta.
// Regressão linear (mínimos quadrados) com intervalos de confiança e de previsão,
// teste t de Welch e média móvel. Sem dependências.

const ST = (() => {
  const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;
  const variance = (a) => { const m = mean(a); return a.reduce((s, x) => s + (x - m) ** 2, 0) / (a.length - 1); };

  // ---- Distribuição t de Student ----
  function lgamma(x) { // Lanczos
    const g = 7, c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
      -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
    if (x < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * x)) - lgamma(1 - x);
    x -= 1; let a = c[0]; const t = x + g + 0.5;
    for (let i = 1; i < 9; i++) a += c[i] / (x + i);
    return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
  }
  function betacf(a, b, x) {
    let qab = a + b, qap = a + 1, qam = a - 1, c = 1, d = 1 - (qab * x) / qap;
    if (Math.abs(d) < 1e-30) d = 1e-30; d = 1 / d; let h = d;
    for (let m = 1; m <= 200; m++) {
      const m2 = 2 * m;
      let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
      d = 1 + aa * d; if (Math.abs(d) < 1e-30) d = 1e-30; c = 1 + aa / c; if (Math.abs(c) < 1e-30) c = 1e-30; d = 1 / d; h *= d * c;
      aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
      d = 1 + aa * d; if (Math.abs(d) < 1e-30) d = 1e-30; c = 1 + aa / c; if (Math.abs(c) < 1e-30) c = 1e-30; d = 1 / d;
      const del = d * c; h *= del; if (Math.abs(del - 1) < 3e-12) break;
    }
    return h;
  }
  function ibeta(x, a, b) { // beta incompleta regularizada
    if (x <= 0) return 0; if (x >= 1) return 1;
    const bt = Math.exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * Math.log(x) + b * Math.log(1 - x));
    return x < (a + 1) / (a + b + 2) ? (bt * betacf(a, b, x)) / a : 1 - (bt * betacf(b, a, 1 - x)) / b;
  }
  // p-valor bilateral de t com df graus de liberdade
  const pTwo = (t, df) => ibeta(df / (df + t * t), df / 2, 0.5);
  // quantil t (bilateral 95% por padrão), por bisseção
  function tCrit(df, alpha = 0.05) {
    let lo = 0, hi = 100;
    for (let i = 0; i < 100; i++) { const mid = (lo + hi) / 2; if (pTwo(mid, df) > alpha) lo = mid; else hi = mid; }
    return (lo + hi) / 2;
  }

  // ---- Regressão linear simples ----
  function ols(xs, ys) {
    const n = xs.length;
    if (n < 3) return null;
    const mx = mean(xs), my = mean(ys);
    let sxx = 0, sxy = 0;
    for (let i = 0; i < n; i++) { sxx += (xs[i] - mx) ** 2; sxy += (xs[i] - mx) * (ys[i] - my); }
    if (sxx === 0) return null;
    const b = sxy / sxx, a = my - b * mx;
    let sse = 0, sst = 0;
    for (let i = 0; i < n; i++) { sse += (ys[i] - a - b * xs[i]) ** 2; sst += (ys[i] - my) ** 2; }
    const df = n - 2, s2 = sse / df, seB = Math.sqrt(s2 / sxx), t = seB ? b / seB : 0, tc = tCrit(df);
    return {
      n, a, b, df, s: Math.sqrt(s2), r2: sst ? 1 - sse / sst : 0, p: seB ? pTwo(Math.abs(t), df) : 1,
      ciB: [b - tc * seB, b + tc * seB], tc, mx, sxx,
      predict: (x) => a + b * x,
      // intervalo de confiança da média (linha) e de previsão (uma nova observação)
      band: (x, newObs = false) => { const se = Math.sqrt(s2 * ((newObs ? 1 : 0) + 1 / n + (x - mx) ** 2 / sxx)); const y = a + b * x; return [y - tc * se, y + tc * se]; },
      // soma de previsões para vários x futuros (cada um com peso w): valor e intervalo de previsão
      sumForecast: (pts) => {
        let s = 0, ws = 0, wx = 0, w2 = 0;
        for (const [x, w] of pts) { s += w * Math.max(0, a + b * x); ws += w; wx += w * (x - mx); w2 += w * w; }
        const se = Math.sqrt(s2 * (w2 + ws * ws / n + wx * wx / sxx));
        return [s, Math.max(0, s - tc * se), s + tc * se];
      },
    };
  }

  // ---- Teste t de Welch (duas médias) ----
  function welch(x, y) {
    if (x.length < 3 || y.length < 3) return null;
    const mx = mean(x), my = mean(y), vx = variance(x), vy = variance(y);
    const se = Math.sqrt(vx / x.length + vy / y.length);
    const df = (vx / x.length + vy / y.length) ** 2 / ((vx / x.length) ** 2 / (x.length - 1) + (vy / y.length) ** 2 / (y.length - 1));
    const t = se ? (my - mx) / se : 0;
    return { mx, my, diff: my - mx, t, df, p: se ? pTwo(Math.abs(t), df) : 1, ci: [my - mx - tCrit(df) * se, my - mx + tCrit(df) * se] };
  }

  const movingAvg = (a, k) => a.map((_, i) => (i + 1 < k ? null : mean(a.slice(i + 1 - k, i + 1))));

  // Frase curta sobre a força da evidência
  function evidence(p) {
    if (p == null) return "";
    if (p < 0.01) return "tendência muito consistente";
    if (p < 0.05) return "tendência consistente";
    if (p < 0.15) return "tendência fraca, ainda pode ser variação normal";
    return "sem tendência clara, as variações parecem aleatórias";
  }
  const fmtP = (p) => (p < 0.001 ? "p < 0,001" : "p = " + p.toFixed(3).replace(".", ","));

  return { mean, variance, ols, welch, movingAvg, pTwo, tCrit, evidence, fmtP };
})();
