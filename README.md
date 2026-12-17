# FakeBuster

FakeBuster checks a short claim against web search passages. It displays a verdict, an explanation and the quoted evidence used by the model. Explanations support English, Hindi, Telugu and Tamil, with automatic detection or manual selection.

🚀 **Live Demo:** [https://fakebuster-tpes.onrender.com](https://fakebuster-tpes.onrender.com)

## Results at a glance

- The earlier [20-claim live comparison](evaluation/intermediate-summary.json) matched 15 labels per mode after transient retries. The evidence rules have since changed. This small English sample does not establish current or multilingual accuracy.
- The [200-case local baseline](evaluation/local-baseline.json) matched 55 labels, with 145 abstentions. This separate DeBERTa experiment uses the same saved search evidence but a different scoring algorithm. Its accuracy was 27.5% and macro F1 was 0.275. Two of 196 cases with reference URLs had an exact normalized source match. Low overlap warrants evidence review even when publishers differ.
- The production Groq evaluation is incomplete because of provider quotas. [Evaluation instructions](evaluation/README.md) explain how to resume without repeating paid searches. No 200-case production accuracy is claimed.
- The application has 40 offline tests covering evidence validation, attribution, historical context, provider failures, the Streamlit interface and evaluation logic.

## Run locally

Use Python 3.12 or 3.13. From the repository root, create a virtual environment and activate it.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, use `source .venv/bin/activate` for activation. Copy `.env.example` to `.env` only if you have no existing configuration. Set `TAVILY_API_KEY` and `GROQ_API_KEY`. The optional `GROQ_MODEL` defaults to `openai/gpt-oss-120b` and must support [strict structured outputs](https://console.groq.com/docs/structured-outputs).

```sh
python -m streamlit run news_validator.py
```

Open the URL printed by Streamlit. Verification sends the claim to Tavily and sends the claim and retrieved passages to Groq. Avoid sensitive information.

## How verification works

| | Quick Search | Deep Dive |
|---|---|---|
| Tavily requests | 2 in parallel with up to 5 results each | Up to 3 with 15 results each |
| Groq requests | 1 assessment | Up to 2 for planning and assessment |
| Evidence | Up to 5 ranked passages | Up to 8 locally ranked sources |
| Analysis | Whole claim | Up to 4 individual statements |

Search starts with two parallel queries. One uses the claim and its context. The other seeks corrections or evidence of misattribution. A result from that second search is reserved when a usable candidate survives deduplication. The query itself has no bearing on the verdict. The assessment sees the full original claim and date. The optional historical cutoff excludes undated results and results published after the claim date. It requires Any Time in the recency selector. Deep Dive asks for English and original-language queries for non-English input. Deep Dive runs one additional distinct planner query, preferring an English query for non-English claims. Language coverage depends on the model. Explicit date filters apply to every query. A five-minute cache holds up to 24 nonempty search responses per Streamlit session. Select **Refresh search results** to clear it. Evaluations bypass this cache.

Both modes rank overlapping windows from up to 12,000 characters of each result using BM25. The pipeline selects one passage per normalized URL and filters near-identical word sequences. Within each selected window BM25 ranks sentences against the original claim and related queries before truncation. Up to five excerpts per source share a 5,200-character total budget. The model schema limits passage IDs to those supplied. Python resolves each ID to its source and text.

The model selects numbered passages, labels their stance and indicates whether the evidence resolves the statement. Python copies the text and derives the verdict. Complete, one-sided support yields TRUE and complete contradiction yields FALSE only if the evidence also passes the checks below. Missing or unresolved evidence yields INSUFFICIENT INFORMATION. FakeBuster validates the source and passage IDs, stance consistency and exact quotes of at least 12 characters against whitespace-normalized passages. In Deep Dive a mix of supported and contradicted statements yields PARTIALLY TRUE. Any unresolved statement leads to INSUFFICIENT INFORMATION. Empty evidence leads to abstention. Failed searches and invalid model responses produce errors without a verdict.

Matching quotes cannot guarantee reliable sources, faithful translations, independence or correct interpretation. Deep Dive can cost more and take longer. Its effect on verdict accuracy is unmeasured.

## Attribution and independent evidence

Choose **Is the underlying claim accurate?** to evaluate the proposition. Simple affirmative English introductions such as “Alex said” are separated before retrieval. The speaker is retained as context. The UI shows the resulting statement. More complex wording and regional-language attribution rely on model interpretation. Choose **Did this person say it?** to preserve the original text and check attribution. A transcript can substantiate that a statement was made. Repeating the statement cannot substantiate its truth.

Each citation has a model-assigned basis and origin. A named direct primary record can resolve a claim. Otherwise, two analyses must come from distinct publisher domains, name separate underlying sources, and contain sufficiently different quotations. The filter rejects unknown origins, common domain variants, overlapping origin names and near-duplicate text. Repetitions are excluded from the vote. Opposing evidence on a single assertion leads to abstention. Only separately checked Deep Dive statements can receive an aggregate mixed verdict.

Domain grouping approximates publisher ownership. Independent domains can still have common owners, and the model can misidentify original records. Inspect the displayed quotations, basis and origin. Historical benchmark scores below predate these checks.

### Targeted regression checks after the intermediate run

These checks reuse known misses for debugging. They are excluded from the original score and are not independent evaluation results.

- Dev 458 had conflicting estimates of one quantity. Both modes abstained in the live recheck, matching the reference.
- Dev 473 involved an attributed statement. Initially Quick Search abstained and Deep Dive rejected a quotation used with opposing stances. After separating the speaker introduction, Quick Search judged the underlying proposition FALSE using two differently sourced analyses. Deep Dive was not retested on that revision.
- Dev 435 hit a provider quota limit before assessment. No result is claimed.

All 200 main benchmark inputs passed a separate offline query-construction check with mocked providers. A full two-mode run may use up to 1,600 Tavily credits and 600 successful model calls, excluding retries. The previous intermediate results predate the new evidence standard.

## Offline tests and evaluation

```sh
python -m unittest discover -s tests -v
python evaluate.py evaluation/smoke.jsonl
python benchmark.py
python evaluate.py evaluation/averitec-200.jsonl
```

The four geometry examples check multilingual data formatting. The first benchmark run downloads the [AVeriTeC development split](https://huggingface.co/chenxwh/AVeriTeC/blob/main/data/dev.json) and checks its SHA-256. Subsequent runs use the local copy. The dataset and generated subset stay out of Git and Docker.

Credit goes to Schlichtkrull, Guo and Vlachos, [AVeriTeC, NeurIPS 2023](https://fever.ai/dataset/averitec.html), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). For noncommercial evaluation, the script selects the first eligible unique English claims per label in file order, retaining reference URLs and dates. It maps 85 Supported to TRUE, 85 Refuted to FALSE and 30 Not Enough Evidence to INSUFFICIENT INFORMATION. Conflicting evidence does not imply a partially correct claim, so those examples are excluded. This is a development subset, not an official benchmark score.

### Offline retrieval diagnostic

For each of the 200 claims, BM25 ranks 475 annotated questions without access to verdicts. A hit means a question annotated for the same claim appeared in the top K. The local run yielded 149/200 at rank 1, 183/200 in the top 5 and mean reciprocal rank 0.817. These figures measure question matching only. They do not measure web retrieval or verdict accuracy.

### Live comparisons

These commands send claims to external providers and consume credits. Start small. Remove the limit for the full subset.

```sh
python evaluate.py evaluation/averitec-200.jsonl --limit 5 --live --depth basic > evaluation/basic-report.json
python evaluate.py evaluation/averitec-200.jsonl --limit 5 --live --depth advanced > evaluation/deep-report.json
```

Reports include per-language confusion counts, abstentions, failures, accuracy, macro F1, latency, tokens, queries and citations. Accuracy and latency exclude failures. Correct per attempt counts failures against the run. Macro F1 includes labels observed in references or predictions among completed cases. Reference hit rates measure whether any annotated URL appears among selected or cited passages after URL normalization. Alternative valid sources may be missed. Review citations manually for actual support.

Live search may retrieve published fact checks and later evidence. Run python benchmark.py again to include speaker and country. Both evaluators use these fields and the original claim date. Add --as-of to evaluate.py to restrict publication dates. This does not recreate the historical search index. Treat these runs as present-day retrospective checks. A separate regional-language benchmark and evidence review are needed to assess multilingual generalization.

### Paired experiments

```sh
python compare.py evaluation/averitec-200.jsonl --limit 3
python compare.py evaluation/averitec-200.jsonl --limit 3 --live evaluation/my-report.json
python evaluate.py evaluation/regional.jsonl
```

The first command previews deterministic IDs interleaved by language and label. Only the second command uses the providers. Give each run a new output path. The report updates after each mode and includes the original claims and evidence. Keep these reports local.

Quick Search and Deep Dive run independently. With --with-reranker, the optional semantic control replays the same plan and search responses but uses an extra model ranking step before assessment. Only ranking and assessment contribute to its incremental usage. Compare verdicts on completed pairs and inspect failures separately. The control cannot eliminate model sampling variance. Missing ranker matches may also change the number of sources reviewed.

Wall time includes throttling. Groq requests retry once for integer Retry-After delays of up to 60 seconds. Cost estimates assume [Groq GPT-OSS 120B](https://console.groq.com/docs/model/openai/gpt-oss-120b) at $0.33 per million input and $0.71 per million output tokens, plus [Tavily](https://docs.tavily.com/documentation/api-credits) at $0.008 per credit, one for basic and two for advanced. These are list-price estimates for successful responses before free allowances and caching discounts. Failed requests may lack usage data.

### Intermediate evaluation protocol

Run these commands from the repository root. The live command consumes provider credits.

```sh
python benchmark.py
python compare.py evaluation/averitec-20.jsonl --limit 20 --cooldown 3 --live evaluation/intermediate-report.json
python summarize_runs.py evaluation/intermediate-report.json --out evaluation/intermediate-summary.json
```

The 20-claim sample excludes the 200 development claims by case-insensitive claim text. The script orders source indices by the SHA-256 digest of holdout-v1- followed by the index and selects eight supported, eight refuted and four insufficient-evidence examples. No examples are labelled partially true. Translations or paraphrases may still cover related events. The sample was unseen in earlier local verification runs. It cannot establish absence from model training data.

Both modes use the same claim date, speaker and country, with retrospective search and no strict publication cutoff. Quick Search runs first. The three-second cooldown between attempts is excluded from wall times. Throttling during an attempt is included. If a paired run is interrupted, repeat the comparison command with --resume to skip already recorded attempts. Use a fresh path for a new experiment.

### Intermediate results

[The metrics-only report](evaluation/intermediate-summary.json) retains all 43 attempts. Quick Search matched 13 of 20 references and Deep Dive matched 14 of 20 on the first pass. One search timed out and two requests were throttled. Only these three infrastructure failures were retried, in a separate report. The incomplete Deep Dive assessment was retained as a failure.

| After provider retries | Quick Search | Deep Dive |
|---|---:|---:|
| Matched labels per claim | 15/20 | 15/20 |
| Completed verdicts | 20 | 19 |
| Insufficient information predictions | 2 | 3 |
| True references matched | 8/8 | 8/8 |
| False references matched | 6/8 | 5/8 |
| Insufficient information references matched | 1/4 | 2/4 |
| Median completed latency | 9.11 s | 20.71 s |
| P95 completed latency | 21.53 s | 30.16 s |

Among 19 completed pairs, Deep Dive alone matched twice and Quick Search alone matched once. One incomplete assessment blocked Deep Dive from issuing a verdict. The modes did not show a clear overall accuracy difference. Published-rate usage estimates across all attempts total $1.20, including 143 Tavily credits. The raw report macro F1 averages over observed labels, which differed across modes because only Quick Search predicted PARTIALLY TRUE.

Only one Quick Search result set and no Deep Dive result sets contained an exact normalized reference evidence URL. URL overlap is a limited diagnostic because current search results and archived annotations can differ. Another limitation is attribution. For example, dev 473 was scored on the underlying allegation while the models evaluated whether the statement was made.

**Change after scoring.** Quick Search labelled two insufficient-evidence examples partially true, including conflicting estimates of one statistic. Partial verdicts now require separate, resolved Deep Dive statements with opposing stances. Quick Search abstains on mixed evidence. The table preserves the original live results. This change has offline regression coverage only.

To retry provider failures separately, add --retry-transient evaluation/intermediate-report.json and specify a different --live output path. Pass both reports to summarize_runs.py in chronological order. Extended quota waits are opt-in with --max-wait in seconds.

### Follow-up pilot with historical context

[Metrics and error counts](evaluation/context-summary.json) for the final three-case run. All three claims were used for development. These figures cannot estimate general accuracy. The full 200-case live evaluation is pending.

| Mode | Matched labels per attempt | Validation failures | Abstentions | Median completed latency |
|---|---:|---:|---:|---:|
| Quick Search | 2/3 | 1 | 1 | 10.22 s |
| Deep Dive | 2/3 | 0 | 2 | 19.79 s |

Both modes rejected the fabricated letter and matched the insufficient-evidence label on the historical GDP quote. On the other historical statement, Quick Search failed stance validation twice and withheld the verdict. Deep Dive found the US death count and the original transcript, but abstained on an unsupported counterfactual estimate. This disagreed with the TRUE reference. No TRUE reference was successfully classified in this pilot.

The final run cost an estimated $0.179 at list prices. Earlier iterations included network failures and a planner that turned metadata into extra assertions. The final planner receives only claim text and target language. The optional context is used during retrieval and assessment. The prior Deep Dive median was 36.84 seconds on two completions. Different rate-limit waits and case coverage prevent attributing the difference solely to code changes. Quick Search showed no measured latency improvement.

### Original live pilot before context handling and local ranking, December 17, 2026

[Metrics and attempt history](evaluation/pilot-summary.json) cover three public English development claims, one per eligible label. Both modes matched one label, disagreed once and failed validation once. Neither accuracy nor F1 from two completed predictions is a reliable generalization estimate.

| Mode | Completed | Correct | Macro F1 on completions | Median completed wall time |
|---|---:|---:|---:|---:|
| Quick Search | 2/3 | 1 | 0.33 | 10.05 s |
| Deep Dive | 2/3 | 1 | 0.33 | 36.84 s |
| Lexical control | 2/2 | 1 | 0.33 | 33.37 s |

Only one claim completed in both app modes. Deep Dive tied the lexical control on both completed pairs. The control ran only after successful Deep Dive checks. Its latency and cost cover replay plus the extra inference. These observations do not demonstrate a ranking advantage.

- Dev 0 matched the false label in all modes.
- Dev 6 concerned a historical US statement. The search returned broader evidence and both deep variants abstained. Quick Search hit a rate limit and on resumption produced incompatible evidence and verdict.
- Dev 9 concerned a historical GDP comparison. Quick Search used retrospective evidence and differed from the insufficient-evidence reference. Deep Dive selected an unknown passage and validation blocked release.

The numbered-passage experiment consumed an estimated 22 Tavily credits and $0.196 total at list prices including Groq and the throttled attempt. Earlier debugging runs used additional credits. The pilot resumed at offset 1 with a 12-second cooldown and increased the retry buffer from 1 to 4 seconds. Cooldowns are outside measured wall time.

To combine compatible reports in chronological order, run `python summarize_runs.py evaluation/first-report.json evaluation/second-report.json --out evaluation/results.json`. The last attempt per ID and mode determines quality metrics. All attempts contribute to usage and failure counts. Use `--offset 1 --cooldown 12` with compare.py to skip the first sampled case and space out calls.

### Regional regression cases

[Regional fixtures](evaluation/regional.jsonl) contain seven scenarios rendered in Hindi, Tamil and Telugu. The false ATM claim is checked against [Rajya Sabha answer 1843](https://sansad.in/getFile/annex/268/AU1843_O7AqZt.pdf?source=pqars). The launch and mixed launch/landing claims use [ISRO's chronology](https://www.isro.gov.in/NSPD2025/assets/pdf/CH3_Landing_Brochure.pdf#page=3). The mixed claim deliberately moves the landing one day earlier. These are authored translations, pending independent native-language review. Keep translated counterparts together and avoid treating them as independent news examples.

## Docker

```sh
docker build -t fakebuster:local .
docker run --rm --env-file .env -p 127.0.0.1:8501:8501 fakebuster:local
```

Use unquoted values in the Docker environment file. The image runs as a non-root user. API keys are supplied at runtime.
