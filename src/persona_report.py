"""Self-contained, escaped HTML report. Can also render an existing JSON output."""

import argparse
from html import escape
import json
from pathlib import Path


SECTIONS = {
    'needs': 'Necessidades', 'pain_points': 'Dificuldades',
    'behaviors': 'Comportamentos', 'motivations': 'Motivações',
    'traits': 'Características', 'values': 'Valores',
    'living_situation': 'Contexto domiciliar', 'children_profile': 'Filhos no domicílio',
    'support_signals': 'Sinais de apoio', 'hypotheses': 'Hipóteses a investigar',
}


def e(value):
    return escape(str(value), quote=True)


def render_report(data):
    personas = data['personas']
    total = data['total_records']
    cards, pages, links = [], [], []
    for position, cluster in enumerate(personas):
        persona = cluster['persona']
        target = f'persona-{position}'
        size = cluster['cluster_size']
        share = size / total * 100 if total else 0
        title = e(persona['title'])
        links.append(f'<a href="#{target}" class="persona-link">{title}<span>{size} registros</span></a>')
        cards.append(f'''<a class="persona-card" href="#{target}"><div class="card-top">
            <span class="eyebrow">Cluster {e(cluster['cluster_id'])}</span><span class="share">{share:.0f}%</span></div>
            <h2>{title}</h2><p>{e(persona['summary'])}</p>
            <div class="card-footer"><span>{size} registros</span><strong>Conhecer persona</strong></div></a>''')
        sections = []
        for field, label in SECTIONS.items():
            values = persona.get(field, [])
            items = ''.join(f'<li>{e(item)}</li>' for item in values)
            body = f'<ul>{items}</ul>' if items else '<p class="muted">Não informado nesta síntese.</p>'
            sections.append(f'<section class="detail {"hypothesis" if field == "hypotheses" else ""}"><h2>{label}</h2>{body}</section>')
        cited = ', '.join(persona.get('representative_ids', [])) or 'Não informados'
        members = ', '.join(cluster.get('record_ids', [])) or 'Indisponíveis neste resultado'
        pages.append(f'''<article id="{target}" class="view persona-view" tabindex="-1">
            <a class="back" href="#overview">Todas as personas</a>
            <div class="eyebrow">Persona representativa · Cluster {e(cluster['cluster_id'])}</div>
            <h1>{title}</h1><div class="badges"><span>{size} registros</span><span>{share:.1f}% da base</span></div>
            <p class="lead">{e(persona['summary'])}</p><div class="detail-grid">{''.join(sections)}</div>
            <section class="evidence"><h2>Registros de referência</h2><p>IDs citados na síntese: {e(cited)}</p>
            <details><summary>Ver todos os IDs do cluster</summary><p>{e(members)}</p></details></section>
            </article>''')
    clustering = data.get('clustering', {})
    metadata = data.get('metadata', {})
    metric = clustering.get('silhouette_score')
    score = f'{metric:.3f}' if metric is not None else 'Indisponível'
    rows = ''.join(f'<tr><td>{e(row["k"])}</td><td>{row["silhouette_score"]:.3f}</td></tr>'
                   if row.get('silhouette_score') is not None else f'<tr><td>{e(row["k"])}</td><td>Indisponível</td></tr>'
                   for row in clustering.get('scores_by_k', []))
    metrics_table = f'<table><thead><tr><th>K avaliado</th><th>Silhouette</th></tr></thead><tbody>{rows}</tbody></table>' if rows else '<p>Métricas não incluídas neste resultado.</p>'
    coverage = ('Todos os registros de cada cluster foram enviados para a síntese.'
                if metadata.get('records_per_persona') == 'all' else
                'Resultado anterior: a cobertura dos registros enviados não foi registrada.')
    return '''<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Atlas de personas</title><style>
:root{color-scheme:light;--ink:#182d35;--muted:#52666e;--line:#dce5e6;--green:#08746c;--bg:#f1f5f6}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 system-ui,-apple-system,sans-serif}
a{color:inherit}a:focus-visible,summary:focus-visible{outline:3px solid #efab39;outline-offset:4px}a{text-decoration:none}
.sidebar{position:fixed;width:280px;inset:0 auto 0 0;background:#142f35;color:#e6f4f2;padding:32px 24px;overflow:auto}
.brand{font-size:1.4rem;font-weight:750;letter-spacing:-.04em}.brand span{color:#91d9cb}.subtitle{color:#acc7ca;font-size:.875rem}
.sidebar nav{margin-top:36px;display:grid;gap:8px}.sidebar nav>a{display:block;padding:12px;border-radius:10px;font-size:.95rem}
.sidebar a:hover,.sidebar a[aria-current="page"]{background:#28474e}.sidebar .persona-link span{display:block;color:#b6cfd1;font-size:.875rem;margin-top:6px}
.nav-label{color:#acc7ca;font-size:.875rem;padding:24px 12px 4px}.sidebar footer{margin-top:38px;color:#acc7ca;font-size:.875rem}
main{margin-left:280px;padding:48px clamp(24px,5vw,80px);max-width:1600px}.eyebrow{text-transform:uppercase;letter-spacing:.12em;font-size:.875rem;font-weight:650;color:var(--green)}
h1{font-size:clamp(2.2rem,4vw,3.7rem);line-height:1.12;letter-spacing:-.045em;max-width:980px;margin:18px 0 24px}h2{line-height:1.3;letter-spacing:-.02em;font-size:1.3rem}
.lead{font-size:1.15rem;color:var(--muted);max-width:900px;margin-bottom:32px}.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:32px 0 42px}
.stat{border-top:2px solid var(--line);padding:16px 0}.stat strong{font-size:2rem;display:block}.stat span{color:var(--muted);font-size:.95rem}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:20px}.persona-card{background:white;border:1px solid var(--line);border-radius:18px;padding:26px;display:flex;flex-direction:column;transition:transform .15s,border-color .15s}
.persona-card:hover{transform:translateY(-3px);border-color:var(--green)}.card-top,.card-footer{display:flex;align-items:center;justify-content:space-between;gap:12px}.share{font-size:1.4rem;color:var(--green);font-weight:700}.persona-card h2{font-size:1.5rem}.persona-card p{color:var(--muted);margin-top:0}.card-footer{margin-top:auto;padding-top:22px;font-size:.875rem}.card-footer strong{color:var(--green)}
.badges{display:flex;flex-wrap:wrap;gap:10px}.badges span{background:#dbeee9;color:#195d51;border-radius:20px;padding:6px 14px;font-size:.95rem}.back{display:inline-block;color:var(--green);margin-bottom:28px;text-decoration:underline}
.detail-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}.detail{background:white;border:1px solid var(--line);padding:24px;border-radius:16px}.detail h2{margin-top:0}.detail ul{padding-left:20px;margin-bottom:0}.detail li+li{margin-top:10px}.hypothesis{background:#fff6df;border-color:#ead6a3}.muted{color:var(--muted)}
.evidence,.method{margin-top:30px;background:white;padding:28px;border-radius:16px;border:1px solid var(--line)}.evidence p{overflow-wrap:anywhere}.note{border-left:3px solid var(--green);padding-left:18px;color:var(--muted);margin-top:36px}summary{cursor:pointer;color:var(--green)}table{border-collapse:collapse;width:100%;margin:20px 0}th,td{text-align:left;padding:12px;border-bottom:1px solid var(--line)}.view[hidden]{display:none}.view:focus{outline:none}
@media(max-width:900px){.sidebar{position:static;width:auto;padding:22px}.sidebar nav{margin-top:16px;display:flex;flex-wrap:wrap;gap:6px}.sidebar .persona-link,.sidebar .nav-label,.sidebar footer{display:none}main{margin:0;padding:28px 20px}.detail-grid{grid-template-columns:1fr}.stats{gap:12px}.stat strong{font-size:1.6rem}}
@media(prefers-reduced-motion:reduce){.persona-card{transition:none}}@media print{.sidebar,.back{display:none}main{margin:0;padding:0}.view[hidden]{display:block}.persona-view{break-before:page}.detail{break-inside:avoid}}
</style></head><body><aside class="sidebar"><a class="brand" href="#overview">Atlas<span> / personas</span></a>
<p class="subtitle">Pesquisa · Comportamentos · Contextos</p><nav aria-label="Navegação principal"><a href="#overview">Visão geral</a><a href="#methodology">Sobre a análise</a><div class="nav-label">EXPLORAR PERSONAS</div>''' + ''.join(links) + '''</nav><footer>Personas sintetizadas por IA.<br>Interprete junto aos dados de origem.</footer></aside><main>
<section id="overview" class="view" tabindex="-1"><div class="eyebrow">Mapa de perfis</div><h1>Pessoas, padrões<br>e necessidades.</h1>
<p class="lead">Explore as personas representativas dos grupos identificados na base. Conheça seus comportamentos, dificuldades e contextos.</p>
<div class="stats">''' + f'<div class="stat"><strong>{e(total)}</strong><span>Registros analisados</span></div><div class="stat"><strong>{len(personas)}</strong><span>Personas representativas</span></div><div class="stat"><strong>{score}</strong><span>Silhouette do agrupamento</span></div></div>' + '<div class="cards">' + ''.join(cards) + '</div><p class="note">' + e(coverage) + ' As personas são sínteses dos grupos, não descrições de indivíduos. Hipóteses aparecem separadas dos demais atributos.</p></section>' + ''.join(pages) + f'''
<section id="methodology" class="view" tabindex="-1"><div class="eyebrow">Contexto da análise</div><h1>Como ler este resultado.</h1>
<p class="lead">Os registros são agrupados por similaridade dos embeddings. Um modelo de linguagem sintetiza uma persona por grupo.</p>
<div class="method"><h2>Origem e processamento</h2><p>Arquivo: {e(data.get('input_file', 'Não informado'))}</p><p>{e(coverage)}</p>
<p>Embeddings: {e(metadata.get('embedding_model', 'Não registrado'))}<br>Personas: {e(metadata.get('chat_model', 'Não registrado'))}<br>Gerado em: {e(metadata.get('generated_at', 'Não registrado'))}</p>
<p>Seleção de K: {e(clustering.get('selection', 'Não registrada'))} · K solicitado/selecionado: {e(clustering.get('selected_k', 'Não registrado'))} · Grupos encontrados: {len(personas)}</p></div>
<div class="method"><h2>Qualidade do agrupamento</h2><p>Silhouette compara coesão e separação dos grupos, de −1 a 1. Valores maiores indicam melhor separação nesta representação; não validam, por si só, a qualidade das personas. Valores indisponíveis indicam ausência de medição ou agrupamento incompatível com a métrica.</p>{metrics_table}
<p>A tabela mostra os valores de K efetivamente avaliados. Em seleção forçada ou bases pequenas, pode haver apenas um valor.</p></div>
<p class="note">Se a origem for o sample do repositório, as respostas são inteiramente fictícias e não representam uma pesquisa com usuários reais.</p></section></main>
<script>
(function() {{
 const views = Array.from(document.querySelectorAll('.view'));
 function navigate() {{
  const requested = location.hash.slice(1) || 'overview';
  const active = views.find(view => view.id === requested) || views[0];
  views.forEach(view => {{ view.hidden = view !== active; }});
  document.querySelectorAll('.sidebar nav a').forEach(link => {{
   if(link.getAttribute('href') === '#' + active.id) link.setAttribute('aria-current','page');
   else link.removeAttribute('aria-current');
  }});
  document.title = active.querySelector('h1').textContent + ' · Atlas de personas';
  active.focus({{preventScroll:true}}); window.scrollTo(0,0);
 }}
 window.addEventListener('hashchange',navigate); navigate();
}})();
</script></body></html>'''


def main():
    parser = argparse.ArgumentParser(description='Render an existing persona JSON as offline HTML.')
    parser.add_argument('input', type=Path)
    args = parser.parse_args()
    destination = args.input.with_suffix('.html')
    if destination.resolve() == args.input.resolve():
        parser.error('Input must not be the output HTML file.')
    destination.write_text(render_report(json.loads(args.input.read_text(encoding='utf-8'))), encoding='utf-8')
    print(destination)


if __name__ == '__main__':
    main()
