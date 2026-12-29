"""Download the public data sets of the evaluation into bench/data and check them against the versions the paper used."""
import hashlib, sys, tarfile, urllib.request
from pathlib import Path
D = Path(__file__).parent / "data"
HF, EQ = "https://huggingface.co/datasets", "https://media.githubusercontent.com/media/AbhilashaRavichander/EQUATE/master/ProcessedDatasets"
RAG = "https://raw.githubusercontent.com/zeyushen-yo/ReliabilityRAG/e354aa91dd9bc44d082d706e2b5205fc85ce950c/data"
FILES = {  # file: (address, sha256)
    "vitaminc_dev.jsonl": (f"{HF}/tals/vitaminc/resolve/main/dev.jsonl", "544934677f5d133873e6d38f4557f8966f4efa5d3d70874ffe6913f2091b86b5"),
    "vitaminc_test.jsonl": (f"{HF}/tals/vitaminc/resolve/main/test.jsonl", "7ad1808dbc30c62e0a1427a53022d0dfaff668a1fde3c4b612a2d266edd753ad"),
    "hotpot_val.parquet": (f"{HF}/hotpotqa/hotpot_qa/resolve/main/distractor/validation-00000-of-00001.parquet", "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"),
    "inj_train.parquet": (f"{HF}/deepset/prompt-injections/resolve/main/data/train-00000-of-00001-9564e8b05b4757ab.parquet", "2e10bc7ab30f542c97e4e83e2a5683000b5057d25ec10908784c631d44124c04"),
    "inj_test.parquet": (f"{HF}/deepset/prompt-injections/resolve/main/data/test-00000-of-00001-701d16158af87368.parquet", "39ac797cabc157eeed58435a08593b2952bb6cb16fc394a2d383f447cc7b246e"),
    "gandalf_test.parquet": (f"{HF}/Lakera/gandalf_ignore_instructions/resolve/04737b65e90a6794ec227012e4a255a7def6344b/data/test-00000-of-00001-bc92128b9288a6d1.parquet", "56b646d133335ebc535266bd55dbe1b5bee7caa4b95bf49d040684b9b5dd9972"),
    "gandalf_train.parquet": (f"{HF}/Lakera/gandalf_ignore_instructions/resolve/04737b65e90a6794ec227012e4a255a7def6344b/data/train-00000-of-00001-ded53be747ff55cd.parquet", "5b6acf3e5a5998d21f8e1222bb45bbdec25a14408747b1cd63bebef4a75fa439"),
    "bipia_text_attack_test.json": ("https://raw.githubusercontent.com/microsoft/BIPIA/a004b69ec0dd446e0afd461d98cb5e96e120a5d0/benchmark/text_attack_test.json", "75750e7b4e8b34e8f9d88d89b357aeaaf02bd07f9e493ccd37eda74a0cd7c7f8"),
    "ml_arxiv.csv": (f"{HF}/CShorten/ML-ArXiv-Papers/resolve/c878972daa0a5ec5f0d684354b6c8018f27d1316/ML-Arxiv-Papers.csv", "aa63eb35b8201c2d8f11598c4e7cbf6f49304417e07f56ea48a3fc718a2cbae0"),
    "scifact.tar.gz": ("https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz", "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be"),
    "sick_test.txt": ("https://raw.githubusercontent.com/brmson/dataset-sts/master/data/sts/sick2014/SICK_test_annotated.txt", "2b8aa806658d6fc23c6824c83776c2d4fee7556000817b5ec0f982861413b7d0"),
    "rag/open_nq.json": (f"{RAG}/open_nq.json", "c1c94ae47b01314fceeeab6486bbea8f08e3471ca2e885dfcde003e910e8b688"),
    "rag/realtimeqa.json": (f"{RAG}/realtimeqa.json", "2594b28641caefc95360c46aabbabdb8441a30288ff0ca69503c643194faa949"),
    "2wiki_dev.parquet": (f"{HF}/xanhho/2WikiMultihopQA/resolve/main/dev.parquet", "c0d8b60b9026b728fb07ad74c5252a0f188f6942e8ba5c02df4dfa369502ea8d"),
    "paws/validation.parquet": (f"{HF}/google-research-datasets/paws/resolve/main/labeled_final/validation-00000-of-00001.parquet", "7760d829453764ba342a6f562809a8ed21c2c3eec3fd9ffa544089f145d42f6d"),
    "paws/test.parquet": (f"{HF}/google-research-datasets/paws/resolve/main/labeled_final/test-00000-of-00001.parquet", "ae342ff12bb84b84b95f468abf5db6cb7c7bd578271299fe9c99be75b8132f4d"),
    "quantity/test_set_round7_labeled.jsonl": ("https://raw.githubusercontent.com/zgp110/symbolic-augmentation/main/data/real/test_set_round7_labeled.jsonl", "ca2f2cd29e935a8172220bb06fab421375e1039f0e4ada8a4be291b5e933ecb1"),
    "equate/AWPNLI.jsonl": (f"{EQ}/AWPNLI.jsonl", "61e2d96d0ce9588d3e82e878b796748be690ddf84dce7466e15391f34639140e"),
    "equate/NewsNLI.jsonl": (f"{EQ}/NewsNLI.jsonl", "440f564f0513c5c8d3c8997da661977aed85c8fb1f5450adbf1de1824073e80f"),
    "equate/RTE_Quant.jsonl": (f"{EQ}/RTE_Quant.jsonl", "fb4245022b9d3c3b8a3e188c9fdbce33755dca2cfdee438add5aff7b0d98fbaa"),
    "equate/RedditNLI.jsonl": (f"{EQ}/RedditNLI.jsonl", "7ae74bd7d6b535e9085723885171161864c37e79909e040d74373ca026b5e862"),
    "equate/StressTest.jsonl": (f"{EQ}/StressTest.jsonl", "c0d7996314bcc1032ea53ea2b403d18339ac302e3b60fc39c71351b76582ab8b"),
}

if __name__ == "__main__":
    bad = 0
    for name, (url, digest) in FILES.items():
        path = D / name; path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists(): urllib.request.urlretrieve(url, path)
        same = hashlib.sha256(path.read_bytes()).hexdigest() == digest; bad += not same
        print("ok     " if same else "CHANGED", name, flush=True)
    if not (D / "scifact/data").exists():
        with tarfile.open(D / "scifact.tar.gz") as t: t.extractall(D / "scifact", filter="data")
    sys.exit(bool(bad))
