"""Self-contained HTML report of a comparison. Every value from data is escaped (outputs are untrusted text)."""
from html import escape


def _fmt(value) -> str:
    if value is None:
        return "–"
    return f"{value:.4g}" if isinstance(value, float) else escape(str(value))


def comparison_html(comparison: dict, baseline_summary: dict, candidate_summary: dict) -> str:
    rows = []
    for name, m in comparison["metrics"].items():
        verdict = "–" if m["candidate_better"] is None else ("better" if m["candidate_better"] else "worse")
        color = {"better": "#067647", "worse": "#b42318"}.get(verdict, "#667085")
        rows.append(f"<tr><td>{escape(name)}</td><td>{_fmt((baseline_summary.get(name) or {}).get('mean'))}</td>"
                    f"<td>{_fmt((candidate_summary.get(name) or {}).get('mean'))}</td><td>{_fmt(m['delta'])}</td>"
                    f"<td>{escape(str(m['ci']))}</td><td style='color:{color};font-weight:600'>{verdict}</td></tr>")
    wtl = comparison["win_tie_loss"]
    total = max(1, wtl["wins"] + wtl["ties"] + wtl["losses"])
    bar = "".join(f"<div style='width:{100 * wtl[k] / total:.1f}%;background:{c}' title='{k}: {wtl[k]}'></div>"
                  for k, c in (("wins", "#12b76a"), ("ties", "#d0d5dd"), ("losses", "#f04438")))
    regressions = "".join(
        f"<div class='reg'><b>{escape(r['item_id'])}</b> {r['baseline']} → {r['candidate']}<p>{escape(r['output'])}</p>"
        + "".join(f"<p class='bad'>Unsupported: {escape(s)}</p>" for s in r["unsupported"]) + "</div>"
        for r in comparison["regressions"][:15])
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Eval comparison</title>
<style>body{{font:14px system-ui,sans-serif;max-width:980px;margin:32px auto;color:#1d2433;padding:0 16px}}
table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #e4e7ec;padding:8px;text-align:left}}
.bar{{display:flex;height:18px;border-radius:9px;overflow:hidden;margin:8px 0 4px}}.reg{{border:1px solid #e4e7ec;border-radius:8px;padding:10px;margin:8px 0}}
.bad{{color:#b42318}}.muted{{color:#667085}}</style></head><body>
<h1>Eval comparison</h1>
<p class="muted">Baseline <b>{escape(comparison['baseline_target'])}</b> ({escape(comparison['baseline'][:8])}) vs candidate
<b>{escape(comparison['candidate_target'])}</b> ({escape(comparison['candidate'][:8])}) on {comparison['items']} items.
"Better/worse" only when the 95% paired-bootstrap interval excludes zero.</p>
<table><tr><th>Metric</th><th>Baseline</th><th>Candidate</th><th>Δ</th><th>95% CI of Δ</th><th>Verdict</th></tr>{''.join(rows)}</table>
<h2>Per item ({escape(wtl['on'])})</h2><div class="bar">{bar}</div>
<p class="muted">{wtl['wins']} wins · {wtl['ties']} ties · {wtl['losses']} losses</p>
<h2>Biggest regressions</h2>{regressions or '<p>None.</p>'}</body></html>"""
