import os
import json
import csv
import time

def load_env(path=".env"):
    try:
        with open(path, "r") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                if "=" in s:
                    k, v = s.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip('"').strip("'")
                    if k and v and k not in os.environ:
                        os.environ[k] = v
    except Exception:
        pass

load_env()


def configure_openai_compatible_env():
    # Reuse OpenAI-compatible clients with the working 360 API settings.
    if "OPENAI_API_KEY" not in os.environ and "ZHINAO_API_KEY" in os.environ:
        os.environ["OPENAI_API_KEY"] = os.environ["ZHINAO_API_KEY"]

    if "OPENAI_BASE_URL" not in os.environ and "ZHINAO_BASE_URL" in os.environ:
        os.environ["OPENAI_BASE_URL"] = os.environ["ZHINAO_BASE_URL"]

    if "MODEL_NAME" not in os.environ and "ZHINAO_MODEL" in os.environ:
        os.environ["MODEL_NAME"] = os.environ["ZHINAO_MODEL"]

# Ensure tiktoken cache directory is writable
def ensure_tiktoken_cache():
    cache_dir = os.environ.get("TIKTOKEN_CACHE_DIR")
    if not cache_dir:
        cache_dir = os.path.join(os.getcwd(), "local", "tiktoken_cache")
        os.environ["TIKTOKEN_CACHE_DIR"] = cache_dir
    try:
        os.makedirs(cache_dir, exist_ok=True)
    except Exception:
        pass

ensure_tiktoken_cache()

def ensure_model_caches():
    base = os.path.join(os.getcwd(), "local")
    hf = os.environ.get("HF_HOME") or os.path.join(base, "hf_home")
    tfm = os.environ.get("TRANSFORMERS_CACHE") or os.path.join(base, "transformers_cache")
    torch_home = os.environ.get("TORCH_HOME") or os.path.join(base, "torch_home")
    for path in [hf, tfm, torch_home]:
        try:
            os.makedirs(path, exist_ok=True)
        except Exception:
            pass
    os.environ.setdefault("HF_HOME", hf)
    os.environ.setdefault("TRANSFORMERS_CACHE", tfm)
    os.environ.setdefault("TORCH_HOME", torch_home)

ensure_model_caches()

def ensure_thread_limits():
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    os.environ.setdefault("MKL_NUM_THREADS", "8")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "8")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "8")
    try:
        import torch
        torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "8")))
        torch.set_num_interop_threads(int(os.environ.get("TORCH_NUM_INTEROP_THREADS", "8")))
    except Exception:
        pass

ensure_thread_limits()

import sys
import argparse
from raptor import RetrievalAugmentation, RetrievalAugmentationConfig, SBertEmbeddingModel
from raptor.SummarizationModels import GPT3TurboSummarizationModel
from raptor.QAModels import GPT3TurboQAModel

configure_openai_compatible_env()

if "OPENAI_API_KEY" not in os.environ and "ARK_API_KEY" in os.environ:
    os.environ["OPENAI_API_KEY"] = os.environ["ARK_API_KEY"]

def build_config():
    return RetrievalAugmentationConfig(
        summarization_model=GPT3TurboSummarizationModel(),
        qa_model=GPT3TurboQAModel(),
        tr_context_embedding_model="SBert",
        tr_embedding_model=SBertEmbeddingModel(),
        tb_embedding_models={"SBert": SBertEmbeddingModel()},
        tb_cluster_embedding_model="SBert"
    )

def run_demo():
    config = build_config()
    RA = RetrievalAugmentation(config=config)
    with open("demo/sample.txt", "r") as f:
        text = f.read()
    RA.add_documents(text)
    print(RA.answer_question("How did Cinderella reach her happy ending?"))
    RA.save("demo/cinderella")
    RA = RetrievalAugmentation(config=config, tree="demo/cinderella")
    print(RA.answer_question("How did Cinderella reach her happy ending?"))

def extract_text(example, context_fields):
    texts = []
    for k in context_fields:
        v = example.get(k)
        if isinstance(v, str) and v.strip():
            texts.append(v)
        elif isinstance(v, list):
            parts = [p for p in v if isinstance(p, str) and p.strip()]
            if parts:
                texts.append("\n\n".join(parts))
    return "\n\n".join(texts)

def extract_question(example, question_fields):
    for k in question_fields:
        v = example.get(k)
        if isinstance(v, str) and v.strip():
            return v
    return None


def load_text_or_chunks(path):
    if path.lower().endswith(".json"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            with open(path, "r") as f:
                data = json.load(f)

        if not isinstance(data, list):
            raise ValueError("AA-LCR chunks JSON must be a list of strings")

        chunks = [item for item in data if isinstance(item, str) and item.strip()]
        if not chunks:
            raise ValueError("AA-LCR chunks JSON is empty or contains no valid text chunks")
        return chunks

    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception:
        with open(path, "r") as f:
            return f.read()

def run_dataset(name, split, limit, question_fields, context_fields):
    try:
        from datasets import load_dataset
    except Exception:
        print("datasets not installed, run: pip install datasets")
        sys.exit(1)

    ds = load_dataset(name, split=split)
    config = build_config()
    RA = RetrievalAugmentation(config=config)

    count = 0
    for ex in ds:
        if count >= limit:
            break
        ctx = extract_text(ex, context_fields)
        q = extract_question(ex, question_fields)
        if not ctx or not q:
            count += 1
            continue
        RA.add_documents(ctx)
        ans = RA.answer_question(q)
        print(f"Q{count+1}: {q}\nA{count+1}: {ans}\n")
        count += 1

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--question_fields", type=str, default="question,prompt,instruction,query")
    parser.add_argument("--context_fields", type=str, default="documents_text,context,text,passages,source_text")
    parser.add_argument("--aa_lcr", action="store_true")
    parser.add_argument("--aa_lcr_merged", type=str, default=os.path.join(os.getcwd(), "aalcr_chunks.json"))
    parser.add_argument("--aa_lcr_csv", type=str, default=os.path.join(os.getcwd(), "AA-LCR", "AA-LCR_Dataset.csv"))
    parser.add_argument("--aa_lcr_limit", type=int, default=100)
    parser.add_argument("--aa_lcr_leaf_cache", type=str, default=os.path.join(os.getcwd(), "local", "trees", "aa_lcr_leaf_nodes.pkl"))
    parser.add_argument("--out", type=str, default=os.path.join(os.getcwd(), "local", "aa_lcr_results.json"))
    parser.add_argument("--tree_cache", type=str, default=os.path.join(os.getcwd(), "local", "trees", "aa_lcr.pkl"))
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--medqa", action="store_true")
    parser.add_argument("--medqa_merged", type=str, default=os.path.join(os.getcwd(), "medqa_clean.txt"))
    parser.add_argument("--medqa_json", type=str, default=os.path.join(os.getcwd(), "medqa.json"))
    parser.add_argument("--medqa_limit", type=int, default=100)
    parser.add_argument("--medqa_text_lines", type=int, default=100000, help="限制读取的文本行数，0表示读取全部")
    parser.add_argument("--medqa_out", type=str, default=os.path.join(os.getcwd(), "local", "medqa_results.json"))
    parser.add_argument("--medqa_tree_cache", type=str, default=os.path.join(os.getcwd(), "local", "trees", "medqa.pkl"))
    parser.add_argument("--medqa_rebuild", action="store_true")
    args = parser.parse_args()

    if args.aa_lcr:
        def run_aa_lcr(merged_path, csv_path, limit, out_path, tree_cache, rebuild, leaf_cache_path):
            use_cache = (not rebuild) and os.path.exists(tree_cache)

            config = build_config()
            if use_cache:
                RA = RetrievalAugmentation(config=config, tree=tree_cache)
            else:
                source_data = load_text_or_chunks(merged_path)
                RA = RetrievalAugmentation(config=config)
                if isinstance(source_data, list):
                    RA.add_chunks(source_data, leaf_nodes_cache_path=leaf_cache_path)
                else:
                    RA.add_documents(source_data, leaf_nodes_cache_path=leaf_cache_path)
                cache_dir = os.path.dirname(tree_cache)
                if cache_dir:
                    os.makedirs(cache_dir, exist_ok=True)
                RA.save(tree_cache)

            results = []
            count = 0
            with open(csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if count >= limit:
                        break
                    question = (row.get("question") or "").strip()
                    expected = row.get("answer")
                    if not question:
                        count += 1
                        continue
                    t0 = time.time()
                    answer = RA.answer_question(question)
                    total_time = time.time() - t0
                    retrieval_time = RA.get_last_retrieval_time()
                    generation_time = RA.get_last_generation_time()
                    results.append({
                        "question": question,
                        "answer": answer if isinstance(answer, str) else str(answer),
                        "expected_answer": expected if isinstance(expected, str) else str(expected),
                        "time": total_time,
                        "answer_length": len(answer) if isinstance(answer, str) else len(str(answer)),
                        "retrieval_time": retrieval_time,
                        "generation_time": generation_time
                    })
                    out_dir = os.path.dirname(out_path)
                    if out_dir:
                        os.makedirs(out_dir, exist_ok=True)
                    with open(out_path, "w", encoding="utf-8") as f:
                        json.dump(results, f, ensure_ascii=False, indent=2)
                    count += 1

            out_dir = os.path.dirname(out_path)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(out_path)

        run_aa_lcr(
            args.aa_lcr_merged,
            args.aa_lcr_csv,
            args.aa_lcr_limit,
            args.out,
            args.tree_cache,
            args.rebuild,
            args.aa_lcr_leaf_cache,
        )
    elif args.medqa:
        def run_medqa(merged_path, json_path, limit, out_path, tree_cache, rebuild, text_lines=0):
            use_cache = (not rebuild) and os.path.exists(tree_cache)

            config = build_config()
            if use_cache:
                RA = RetrievalAugmentation(config=config, tree=tree_cache)
            else:
                try:
                    with open(merged_path, "r", encoding="utf-8") as f:
                        if text_lines > 0:
                            lines = []
                            for i, line in enumerate(f):
                                if i >= text_lines:
                                    break
                                lines.append(line)
                            merged_text = "".join(lines)
                            print(f"读取了前 {len(lines)} 行文本")
                        else:
                            merged_text = f.read()
                except Exception:
                    with open(merged_path, "r") as f:
                        if text_lines > 0:
                            lines = []
                            for i, line in enumerate(f):
                                if i >= text_lines:
                                    break
                                lines.append(line)
                            merged_text = "".join(lines)
                            print(f"读取了前 {len(lines)} 行文本")
                        else:
                            merged_text = f.read()
                RA = RetrievalAugmentation(config=config)
                RA.add_documents(merged_text)
                cache_dir = os.path.dirname(tree_cache)
                if cache_dir:
                    os.makedirs(cache_dir, exist_ok=True)
                RA.save(tree_cache)

            results = []
            count = 0
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    qa_data = json.load(f)
            except Exception:
                with open(json_path, "r") as f:
                    qa_data = json.load(f)
            
            for item in qa_data:
                if count >= limit:
                    break
                question = (item.get("prompt") or "").strip()
                expected = item.get("expected_answer")
                if not question:
                    count += 1
                    continue
                t0 = time.time()
                answer = RA.answer_question(question)
                total_time = time.time() - t0
                retrieval_time = RA.get_last_retrieval_time()
                generation_time = RA.get_last_generation_time()
                results.append({
                    "question": question,
                    "answer": answer if isinstance(answer, str) else str(answer),
                    "expected_answer": expected if isinstance(expected, str) else str(expected),
                    "time": total_time,
                    "answer_length": len(answer) if isinstance(answer, str) else len(str(answer)),
                    "retrieval_time": retrieval_time,
                    "generation_time": generation_time
                })
                out_dir = os.path.dirname(out_path)
                if out_dir:
                    os.makedirs(out_dir, exist_ok=True)
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(results, f, ensure_ascii=False, indent=2)
                count += 1

            out_dir = os.path.dirname(out_path)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(out_path)

        run_medqa(args.medqa_merged, args.medqa_json, args.medqa_limit, args.medqa_out, args.medqa_tree_cache, args.medqa_rebuild, args.medqa_text_lines)
    elif args.dataset:
        q_fields = [s.strip() for s in args.question_fields.split(",") if s.strip()]
        c_fields = [s.strip() for s in args.context_fields.split(",") if s.strip()]
        run_dataset(args.dataset, args.split, args.limit, q_fields, c_fields)
    else:
        run_demo()

if __name__ == "__main__":
    main()
