"""Pack the source files into one self-contained Colab notebook."""
import json
from pathlib import Path

SRC = Path(__file__).resolve().parent
FILES = ["gpsr.py", "make_data.py", "challenge.py", "train.py", "publish.py"]


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(True)}


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


cells = [
    md("# ListingPass: fine-tune Qwen3-1.7B for GPSR listing checks\n"
       "Runtime > Change runtime type > **T4 GPU**, then run the cells in order."),
    md("### 1. Install"),
    code('!pip install -q "transformers>=4.55,<5" "peft>=0.17" accelerate\n'
         '# Colab ships an old torchao that PEFT rejects; this project does not use it.\n'
         '!pip uninstall -y -q torchao\n!nvidia-smi\n%mkdir -p /content/listingpass\n%cd /content/listingpass'),
    md("### 2. Write the project files (just run)"),
]
cells += [code(f"%%writefile {name}\n" + (SRC / name).read_text(encoding="utf-8")) for name in FILES]
cells += [
    md("### 3. Build the datasets"),
    code('!python -c "import make_data; make_data.generate(\'data\')"\n'
         '!python -c "import challenge, json; open(\'data/challenge.jsonl\',\'w\').writelines(json.dumps(r)+chr(10) for r in challenge.examples())"'),
    md("### 4. Base scores, training, fine-tuned scores"),
    code("!python train.py"),
    md("### 5. Convert to 4-bit GGUF"),
    code("!git clone -q --depth 1 https://github.com/ggml-org/llama.cpp /content/llama.cpp\n"
         "!pip install -q /content/llama.cpp/gguf-py sentencepiece\n"
         "!python /content/llama.cpp/convert_hf_to_gguf.py merged --outfile listingpass-f16.gguf --outtype f16\n"
         "!cmake -S /content/llama.cpp -B /content/llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF > /dev/null\n"
         "!cmake --build /content/llama.cpp/build --target llama-quantize -j 4 > /content/build.log\n"
         "!/content/llama.cpp/build/bin/llama-quantize listingpass-f16.gguf listingpass-q4_k_m.gguf Q4_K_M\n"
         "!ls -lh *.gguf"),
    md("### 6. Upload to Hugging Face\nPaste a **Write** token in the box that appears. Never share it anywhere else."),
    code("from huggingface_hub import login\nlogin()"),
    code("!python publish.py"),
    md("### 7. Download the evidence (results and outputs)"),
    code("!zip -qr evidence.zip outputs data\nfrom google.colab import files\nfiles.download('evidence.zip')"),
]

notebook = {
    "nbformat": 4, "nbformat_minor": 0,
    "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"},
                 "kernelspec": {"name": "python3", "display_name": "Python 3"}},
    "cells": cells,
}
path = SRC.parent / "ListingPass_Colab.ipynb"
path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
print("wrote", path.name, len(cells), "cells")
