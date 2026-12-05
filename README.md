# synthetic-persona-clustering
LLM-powered pipeline to cluster structured data and synthesize UX personas.
# Synthetic Personas (Clustering + LLM)

This repo generates **one synthetic persona per cluster** from structured records:
- Create embeddings for each record
- Cluster similar records with KMeans
- Use a chat LLM to synthesize one persona per cluster
- Export results as JSON

## Quickstart

```bash
python -m venv venv
# macOS / Linux:
source venv/bin/activate
# Windows:
venv\Scripts\activate
pip install -r requirements.txt
```

1) Copy `.env.example` to `.env` in the project root and fill in the six embedding/chat endpoint, API key, and deployment values. Use OpenAI-compatible API base URLs and model/deployment names accepted by your provider. The script loads this file automatically; existing environment variables take precedence.
2) Run the persona pipeline:

When both models use OpenAI, you can set `OPENAI_API_KEY` once and omit
`EMBEDDING_API_KEY` and `CHAT_API_KEY`. Explicit per-model keys take precedence;
a literal `${OPENAI_API_KEY}` reference also uses the shared key. Unresolved
references are rejected before any API call.

```bash
python src/persona_pipeline.py
```

By default, this reads the 36 synthetic questionnaire responses in `docs/sample_input.json` and writes
`outputs/personas.json` plus `outputs/personas.html`, creating the output directory when needed. Relative paths
are resolved from the project root. Generated outputs are excluded from Git.

Leave `FORCE_K` blank for automatic selection. If set, it must be between 2 and
the number of input records. At least two records are required. Configuration is
checked before API calls; running the pipeline requires credentials and may incur
provider charges. The bundled data illustrates the input format, not clustering quality.

## Sample questionnaire dataset

`docs/sample_input.json` contains 36 entirely fictional responses in Brazilian
Portuguese about **Bolso em Dia**, a fictional personal finance app. No responses
were collected from people or copied from real customer data. IDs `Q001`–`Q036`
identify synthetic records only. The file uses the pipeline's `{"rows": [...]}` format.

The imagined questionnaire covers:

| Fields | Question / response format |
| --- | --- |
| `idade`, `genero`, `cidade`, `uf` | Age in years, self-described gender, city and state |
| `escolaridade`, `ocupacao` | Education level and current occupation |
| `renda_pessoal_mensal` | Personal monthly income bracket in BRL, including “Prefiro não informar” |
| `arranjo_domiciliar`, `pessoas_no_domicilio`, `filhos_menores_no_domicilio` | Living arrangement, household size including respondent, and number of children under 18 living there |
| `familiaridade_digital`, `dispositivo_principal` | Self-rated digital familiarity (Baixa/Média/Alta) and primary device |
| `tempo_de_uso_meses`, `plano`, `frequencia_de_uso` | Months using the app, current plan and usage frequency |
| `funcionalidades_utilizadas` | Features used; multiple-choice answers stored as a JSON array |
| `principal_objetivo`, `principal_dificuldade` | Main reason for using the product and main difficulty |
| `organizacao_antes_do_produto` | How finances were organized before using the app |
| `notificacoes`, `contas_bancarias_conectadas` | Notification setting and number of connected bank accounts |
| `satisfacao_1_a_5` | Satisfaction, from 1 (very dissatisfied) to 5 (very satisfied) |
| `probabilidade_recomendar_0_a_10` | Likelihood of recommending, from 0 (not at all likely) to 10 (extremely likely) |
| `melhoria_prioritaria`, `comentario_livre` | Most wanted improvement and an open-ended comment |

Behavioral variation includes expense tracking, bill reminders, savings goals,
bank synchronization, variable income planning and occasional use. Demographic
attributes vary across these situations; they are not intended to explain behavior.
Some answers deliberately overlap, and no target cluster or persona label is supplied.

This is a small, deliberately constructed demonstration dataset with repeated
answer patterns, not a representative survey or a clustering benchmark. The six
behavioral situations do not prescribe the number of clusters. Any resulting
personas describe fictional responses, not findings about real users.

## Offline tests

After installing the dependencies, run from the project root:

```bash
python -m unittest discover -s tests -v
```

No API credentials are needed. Tests simulate embedding and chat responses,
run real KMeans and automatic K selection, and verify the exported JSON in a
temporary directory. They also check invalid inputs/configuration, embedding
batches, and protection against overwriting input files. Network connections are
blocked during tests. These checks validate pipeline behavior, not the quality
of model-generated personas or compatibility with a live API provider.

## Input format

Recommended input JSON:

```json
{
  "rows": [
    { "id": "1", "city": "Sao Paulo", "plan": "Premium", "main_pain": "..." },
    { "id": "2", "city": "Campinas", "plan": "Basic", "main_pain": "..." }
  ]
}
```

## Output

Writes a JSON to `OUTPUT_JSON_PATH` with clusters and one persona per cluster,
and a standalone HTML report with the same basename. Open `outputs/personas.html`
directly in a browser: it includes an overview, navigation between personas,
supporting record IDs and a methodology/metrics page. No server or external assets
are needed. Model-generated text is escaped before inclusion in HTML.

Every record and all its fields are sent to the chat model for its cluster;
there is no sampling or field truncation. `MAX_ROWS_CLUSTER` is no longer used.
Large clusters may exceed the model's context limit; the pipeline does not silently
drop records. Embedding input fields are unchanged.

Persona validation requires non-empty `persona_id`, `title` and `summary` strings,
all documented array fields as lists of non-empty strings, and a matching cluster
persona ID. Cited record IDs must be unique and belong to that cluster, with at
least one citation when IDs are available. Empty arrays are allowed for unsupported
attributes. This validates structure and membership, not factual accuracy.

The JSON also includes:

- `metadata`: UTC generation time, embedding/chat model names and full-record coverage.
- `clustering`: KMeans settings, automatic/forced selection, selected K, actual
  cluster count, final silhouette score and scores for evaluated K values.
- `record_ids` and `record_indices` per cluster: membership IDs where available and
  zero-based input positions, including records without IDs.

A null silhouette score means it cannot be calculated (for example, one cluster
or one cluster per record). Forced K and the small-input fallback only report the
selected K. Metrics describe separation in embedding space, not persona validity.

To render an existing result without calling the API:

```bash
python src/persona_report.py outputs/personas.json
```

Older JSON outputs can be rendered, but missing metrics and provenance are shown
as unavailable. Run the pipeline again to produce the new metadata and personas
based on all records.

## Excel → JSON (optional)

If your source data is in Excel, use:

```bash
python src/excel_to_json.py
```

It converts `.xlsx` files into the `{"rows":[...]}` JSON format expected by the persona pipeline.

Set `EXCEL_INPUT_FOLDER` and `JSON_OUTPUT_FOLDER` in `.env` (defaults: `data`
and `outputs/converted`). Relative paths are resolved from the project root;
existing environment variables take precedence over `.env`. The input folder
must exist; the output folder is created automatically.

The converter reads the first worksheet of each `.xlsx` file directly in the
input folder, using its first row as column names. Excel temporary files starting
with `~$` are skipped. Each workbook produces `<workbook-name>.json`; existing
JSON files with that name are replaced. Blank or whitespace-only cells become
`"NA"`, and values are read as strings. IDs stored as text retain leading zeros;
display formatting on numeric Excel cells is not retained.

To generate personas from a converted workbook, set `INPUT_JSON_PATH` to its
JSON path, for example `outputs/converted/questionnaire.json`, then run
`python src/persona_pipeline.py`.

## Safety

- Do not commit `.env` or real datasets to GitHub.
- Keep real data local (e.g., in `data/`) and ignore it via `.gitignore`.
