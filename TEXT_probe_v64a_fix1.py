#!/usr/bin/env python3
"""V64A: train-only, label-free feasibility audit; no model or predictions."""
import argparse
import json
import hashlib
from pathlib import Path
import pickle
import random
import re
from collections import Counter

DATA_SHA = "168ca74ff1bab715bc7863757bcee18d7152b7f6e2fcd8a3ee9a551cfb325b18"
VOCAB_SHA = "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"
NATIVE_LENGTH = 50
MODALITIES = ("audio_clue", "visual_clue")
FLAGS = re.I
MARKER = re.compile(
    r"\b(?:which\s+(?:(?:may|might|could)\s+)?"
    r"(?:suggests?|indicates?|implies?|conveys?|reflects?|signals?)|"
    r"suggesting|indicating|implying|conveying|reflecting|signaling|"
    r"giving\s+(?:the|an)\s+impression(?:\s+of)?|as\s+if)\b", FLAGS
)
# Conservative lexicons: ambiguous descriptions retain the original input.
AFFECT = re.compile(
    r"\b(?:emotion\w*|sentiment\w*|enthusias\w*|excit\w*|happy|happiness|sad\w*|"
    r"angry|anger|frustrat\w*|disappoint\w*|skepti\w*|contemplat\w*|"
    r"confus\w*|anxi\w*|nervous\w*|discomfort|uncomfort\w*|"
    r"interest\w*|engag\w*|disengag\w*|bored\w*|"
    r"surpris\w*|joy\w*|fear\w*|concern\w*|worr\w*|"
    r"reliev\w*|relief|satisf\w*|dissatisf\w*|"
    r"hope\w*|anticipat\w*|resign\w*|hesitat\w*|"
    r"thoughtful\w*|introspect\w*|reflective|detached|"
    r"annoy\w*|irritat\w*|stress\w*|tense|tension|"
    r"positive|negative|neutral|confidence|confident|"
    r"amuse\w*|sarcas\w*|ironi\w*|disgust\w*|"
    r"curios\w*|curious|uncertain\w*|emphasis|affection\w*|"
    r"serious\w*|calm\w*|relax\w*|somber|cheerful\w*|"
    r"proud|pride|passion\w*|weary|weariness|agitat\w*|"
    r"determined|determination|empat\w*|sympat\w*|"
    r"optimis\w*|pessimis\w*|regret\w*|mood|attitude)\b", FLAGS
)
SENSORY = re.compile(
    r"\b(?:tone|pitch|volume|pace|speed|loud\w*|quiet\w*|monoton\w*|"
    r"pause\w*|speech|voice|rhythm|intonation|whisper\w*|"
    r"slower|faster|slow\w*|fast\w*|"
    r"eyebrow\w*|brow\w*|mouth|lip\w*|eye\w*|gaze|"
    r"head|hand\w*|arm\w*|shoulder\w*|"
    r"smil\w*|frown\w*|furrow\w*|blink\w*|nod\w*|"
    r"gestur\w*|posture|movement\w*|mov\w*|"
    r"facial|face|expression\w*|look\w*|"
    r"rais\w*|lower\w*|lean\w*|turn\w*|"
    r"speak\w*|talk\w*|laugh\w*|sigh\w*|"
    r"body|breath\w*|tears|cry\w*)\b", FLAGS
)

def normalize(s):
    if not isinstance(s, str):
        raise TypeError("Clue is not a string: " + str(type(s)))
    return " ".join(s.split())

def separate(s):
    """Return (candidate, category, reason); no synthetic observation generation."""
    s = normalize(s)
    if not s:
        return s, "empty", "empty"
    out, cuts = [], 0
    for sent in re.split(r"(?<=[.!?])\s+", s):
        marker = MARKER.search(sent)
        if marker:
            prefix = sent[:marker.start()].rstrip(" ,;:-")
            prefix = re.sub(r"\b(?:and|which)$", "", prefix, flags=FLAGS).rstrip(" ,;:-")
            suffix = sent[marker.end():]
            if AFFECT.search(suffix):
                # Never remove a mixed observation/inference suffix or an
                # inferred prefix. Such examples are not automatically separable.
                if SENSORY.search(prefix) and not AFFECT.search(prefix) and not SENSORY.search(suffix):
                    out.append(prefix + (sent[-1] if sent[-1:] in ".!?" else "."))
                    cuts += 1
                    continue
                return s, "ambiguous", "mixed_or_no_observation_prefix"
        if AFFECT.search(sent):
            return s, "ambiguous", "unseparated_affect"
        out.append(sent)
    if cuts:
        return " ".join(out), "split", "explicit_inference_suffix"
    return s, "unchanged", "no_explicit_affect_suffix"

def self_test():
    cases = [
        ("The tone is low and monotonous , conveying a sense of skepticism or contemplation .",
         "split", "The tone is low and monotonous."),
        ("The character speaks at a fast pace and with high volume , giving the impression of being enthusiastic rather than merely excited .",
         "split", "The character speaks at a fast pace and with high volume."),
        ("Her eyebrows are raised, suggesting surprise.", "split", "Her eyebrows are raised."),
        ("Her facial expression appears somewhat confused, with slightly raised eyebrows.", "ambiguous", None),
        ("Her mouth is moving, indicating that she is speaking.", "unchanged", None),
        ("His tone is low, suggesting discomfort, and his eyebrows are raised.", "ambiguous", None),
        ("The voice is low, conveying sadness. She seems nervous.", "ambiguous", None),
        ("The woman sits in a room.", "unchanged", None),
        ("", "empty", ""),
    ]
    for raw, kind, expected in cases:
        candidate, observed, _ = separate(raw)
        assert observed == kind, (raw, observed, kind)
        assert candidate == (normalize(raw) if expected is None else expected), (raw, candidate)
    print("V64A_PARSER_SELF_TEST_PASS", len(cases), flush=True)

def dump(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

def clip(s):
    return s if len(s) <= 350 else s[:350] + " ...[clipped]"

def audit(train, tok):
    n = len(train["id"])
    if n != 1284:
        raise ValueError("Expected MOSI train 1284, got " + str(n))
    print("=== V64A_RESULT_BEGIN ===")
    print("TRAIN_ONLY", n, "LABELS_USED=False MODEL_LOADED=False TEST_RELEASE=False")
    print("TOKENIZER", type(tok).__name__, "NATIVE_WINDOW", NATIVE_LENGTH)
    special_ids = set(tok.all_special_ids)

    def encode(s):
        # Match native preprocessing: tokenize fully, then take the first
        # 50 positions (do NOT force SEP into position 50).
        return tok.encode(s, add_special_tokens=True, truncation=False, verbose=False)

    def lexical(ids):
        # Exclude special tokens and punctuation-only token differences.
        return [i for i in ids if i not in special_ids
                and any(c.isalnum() for c in tok.convert_ids_to_tokens(i))]

    effective = {}
    for key in MODALITIES:
        raw, stored = train[key], train[key + "_bert"]
        if len(raw) != n or len(stored.shape) != 3 or stored.shape[0] != n or stored.shape[1] != 3 or stored.shape[2] < NATIVE_LENGTH:
            raise ValueError("Unexpected field shape: " + key + " " + str(stored.shape))
        counts, reasons = Counter(), Counter()
        samples = {"split": [], "ambiguous": []}
        eligible = set()
        ratios, window_ratios = [], []
        for i, val in enumerate(raw):
            s = normalize(val)
            candidate, kind, reason = separate(s)
            counts[kind] += 1
            reasons[reason] += 1
            native_ids = stored[i, 0, :NATIVE_LENGTH].astype(int).tolist()
            native_mask = stored[i, 1, :NATIVE_LENGTH]
            if not ((native_mask == 0) | (native_mask == 1)).all():
                raise ValueError("Non-binary native attention mask")
            native_active = [t for t, m in zip(native_ids, native_mask) if m == 1]
            original = encode(s)
            before = original[:NATIVE_LENGTH]
            native_match = before == native_active
            counts["native_prefix_match"] += int(native_match)
            counts["clipped_source"] += int(len(original) > NATIVE_LENGTH)
            if kind == "split":
                after_full = encode(candidate)
                after = after_full[:NATIVE_LENGTH]
                changed = before != after
                substantive = lexical(before) != lexical(after)
                counts["split_native_match"] += int(native_match)
                counts["split_window_any_change"] += int(changed)
                counts["split_window_lexical_change_proxy"] += int(substantive)
                counts["split_window_lexical_change_native_match"] += int(substantive and native_match)
                counts["split_outside_window"] += int(not changed)
                ratios.append(len(lexical(after_full)) / max(1, len(lexical(original))))
                if substantive and native_match:
                    eligible.add(i)
                    window_ratios.append(len(lexical(after)) / max(1, len(lexical(before))))
                samples[kind].append((i, s, candidate, native_match, substantive))
            elif kind == "ambiguous":
                samples[kind].append((i, s, candidate, native_match, False))
        effective[key] = eligible
        for k in ("split", "ambiguous", "unchanged", "empty", "native_prefix_match",
                  "split_native_match", "split_window_any_change", "split_window_lexical_change_proxy",
                  "split_window_lexical_change_native_match", "split_outside_window"):
            counts.setdefault(k, 0)
        print("MODALITY", key, dump(dict(counts)))
        print("REASONS", key, dump(dict(reasons)))
        print("COVERAGE", key, dump({
            "raw_split_pct": round(100 * counts["split"] / n, 2),
            "native_prefix_match_pct": round(100 * counts["native_prefix_match"] / n, 2),
            "effective_native_match_pct": round(100 * len(eligible) / n, 2),
            "raw_lexical_retention_mean": round(sum(ratios) / len(ratios), 4) if ratios else None,
            "window_lexical_retention_mean_on_effective": round(sum(window_ratios) / len(window_ratios), 4) if window_ratios else None,
        }))
        rng = random.Random(18)
        for kind, limit in (("split", 3), ("ambiguous", 2)):
            for i, s, c, match, changed in rng.sample(samples[kind], min(limit, len(samples[kind]))):
                print("EXAMPLE", key, kind, dump({
                    "index": i, "id": str(train["id"][i]),
                    "native_match": match, "window_lexical_change": changed,
                    "original": clip(s), "candidate": clip(c),
                }))
    a, v = (effective[k] for k in MODALITIES)
    print("EFFECTIVE_SAMPLE_COUNTS", dump({
        "audio_only": len(a - v), "visual_only": len(v - a),
        "both": len(a & v), "at_least_one": len(a | v),
        "neither": n - len(a | v), "n": n,
    }))
    print("INTERPRETATION heuristic_only_not_verified_observation; no_performance_claim")
    print("=== V64A_RESULT_END ===")

def local_file(explicit, candidates, name, directory_leaf=None):
    paths = [explicit] if explicit is not None else candidates
    attempted = []
    for item in paths:
        p = Path(item).expanduser()
        if directory_leaf and p.is_dir():
            p = p / directory_leaf
        attempted.append(str(p))
        if p.is_file():
            return p.resolve()
    raise SystemExit("V64A missing local " + name + "; tried " + str(attempted)
                     + ". Use --data or --bert with the existing local path. No download attempted.")

def check_sha(p, expected, name):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    digest = h.hexdigest()
    if digest != expected:
        raise SystemExit("V64A " + name + " fingerprint mismatch: " + str(p)
                         + " actual=" + digest + " expected=" + expected)
    print("V64A_LOCAL_FILE", name, str(p), "SHA256", digest, flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="Existing MOSI pickle; default searches historical and relative paths")
    ap.add_argument("--bert", help="Existing BERT vocab.txt or its parent directory")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    self_test()
    if args.self_test:
        return
    # Use the exact paths/hashes in V28's archived locked manifest.
    vocab = local_file(args.bert, [
        "/code/AAAI/DLF/bert-base-uncased/vocab.txt",
        "pretrained_model/bert-base-uncased/vocab.txt",
        "pretrained_model/vocab.txt",
    ], "BERT vocabulary", directory_leaf="vocab.txt")
    data = local_file(args.data, [
        "/data4t/lyx/datasets/TEXT/mosi_unaligned_50_reason.pkl",
        "datasets/mosi_unaligned_50_reason.pkl",
    ], "MOSI data")
    check_sha(vocab, VOCAB_SHA, "vocab")
    check_sha(data, DATA_SHA, "dataset")
    # Direct slow tokenizer construction: requires only the vocabulary.
    # No AutoConfig, HF cache resolution, model weights or network access.
    from transformers import BertTokenizer
    tok = BertTokenizer(vocab_file=str(vocab), do_lower_case=True)
    # Trusted local project dataset only. Deserialize pickle but inspect train
    # fields exclusively. No label access, Valid/Test evaluation or fitting.
    with data.open("rb") as f:
        train = pickle.load(f)["train"]
    audit(train, tok)

if __name__ == "__main__":
    main()
