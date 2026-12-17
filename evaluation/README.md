# Reproducing the evaluation

All commands run from the repository root. Model and data downloads are optional. Never publish raw search responses or private claim logs.

## English evaluation

1. Run `python benchmark.py` to prepare the fixed 200-case AVeriTeC sample and the separate 20-case intermediate sample. Dataset credit and licensing are in the main README.
2. Run `python frozen.py collect` to query Tavily twice per main claim. This uses up to 400 credits on a fresh run. Reruns skip cached query hashes. Results reflect the web at retrieval time.
3. Run `python frozen.py score --limit 10` to score a batch using Groq. Reruns skip saved IDs. The command pauses on provider errors. The progress report excludes retrieval latency and cost. Keep model and pipeline versions fixed across batches.
4. For independent local inference, install the optional packages in a separate folder and download the pinned [ONNX Community conversion of DeBERTa NLI](https://huggingface.co/onnx-community/nli-deberta-v3-xsmall-ONNX/tree/e8b96a58cbfed9e8d43932208db32a2a74a98e51).

```powershell
python -m pip install --target .bench-libs onnxruntime==1.32.0 tokenizers==1.0.0 openpyxl==3.1.5
New-Item -ItemType Directory -Force evaluation/local-model
$repo = "https://huggingface.co/onnx-community/nli-deberta-v3-xsmall-ONNX/resolve/e8b96a58cbfed9e8d43932208db32a2a74a98e51"
foreach ($file in "config.json","tokenizer.json","onnx/model_quantized.onnx") {
    Invoke-WebRequest "$repo/$file" -OutFile ("evaluation/local-model/"+[IO.Path]::GetFileName($file))
}
python local_eval.py
```

The baseline pairs the selected excerpts from each publisher with the claim, truncating at 256 tokens. It requires two publisher domains with entailment or contradiction probability at least 0.75 and no strong opposing signal. Otherwise it abstains. The threshold is a heuristic. Unlike the application it does not evaluate origin names, decompose a claim or generate an explanation. Its recorded latency excludes web requests.

## Regional cases

The 21 fixtures are seven scenarios in each of Hindi, Tamil and Telugu. They include contrastive changes to the Union vote weight in India's GST Council and the term of the ICJ presidency. References include [Article 279A(9)](https://www.gstcouncil.gov.in/sites/default/files/2024-02/consti-amend-act.pdf#page=4) and [Article 21 of the ICJ Statute](https://www.un.org/en/about-us/un-charter/statute-of-the-international-court-of-justice). Independent language review is pending.

For additional candidates, the [MMM-TREND dataset](https://github.com/elephant-trunks/MMM-TREND/tree/81739588f67f507aef4a9d060343304928cec1c9) was screened separately. Download data/complete_dataset_v1.2.xlsx from that revision to evaluation/local-model-mmm.xlsx and run `python regional_import.py`. The importer verifies the workbook hash and writes a Git-ignored candidate file. A dataset label may refer to a rumor while the title refutes it. Reviewers should recover the original proposition and confirm the verdict against a linked source before scoring any of these titles.
