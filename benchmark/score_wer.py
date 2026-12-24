"""Scores the files `transcriber-wer` writes: word error rate (English) or character error rate (other languages).

pip install whisper-normalizer jiwer
python score_wer.py results/default.tsv ...            # English: Whisper's own text normalizer, then WER
python score_wer.py --characters results/default.tsv   # spacing varies between writers (Korean): CER without spaces

The interval is a 95% bootstrap over recordings.
"""
import argparse
import csv
import random

import jiwer
from whisper_normalizer.basic import BasicTextNormalizer
from whisper_normalizer.english import EnglishTextNormalizer

parser = argparse.ArgumentParser()
parser.add_argument("files", nargs="+")
parser.add_argument("--characters", action="store_true")
args = parser.parse_args()

clean = BasicTextNormalizer() if args.characters else EnglishTextNormalizer()
units = (lambda text: list(clean(text).replace(" ", ""))) if args.characters else (lambda text: clean(text).split())

for path in args.files:
    with open(path, encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file, delimiter="\t", quoting=csv.QUOTE_NONE))
    pairs = []
    for row in rows:
        reference = units(row["reference"])
        out = jiwer.process_words(" ".join(reference), " ".join(units(row["heard"] or "")))
        pairs.append((out.substitutions + out.deletions + out.insertions, len(reference)))
    rate = lambda sample: 100 * sum(e for e, _ in sample) / sum(n for _, n in sample)
    rng = random.Random(1)
    draws = sorted(rate(rng.choices(pairs, k=len(pairs))) for _ in range(1000))
    speed = sum(float(r["audio_seconds"]) for r in rows) / sum(float(r["seconds"]) for r in rows)
    print(f"{path}: {'CER' if args.characters else 'WER'} {rate(pairs):.2f}% "
          f"[{draws[25]:.2f}, {draws[974]:.2f}], {len(pairs)} recordings, {speed:.1f}x real time")
