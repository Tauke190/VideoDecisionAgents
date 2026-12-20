"""Write data/benchmarks/videomme/questions.jsonl (Video-MME, 2700 multiple-choice questions, 900 videos) for UHS.

Reads the lmms-eval Video-MME parquet (lmms-lab/Video-MME, videomme/test-00000-of-00001.parquet) and writes rows in
the LVBench format hierarchical_videosiah.py reads: query, options 'A. text' (as published), answer_index (from the
answer letter), question_type [duration group, task_type] (-> sub_category, so the answer summary has per-duration
and per-task accuracies), video_path relative to the questions file. Setting: without subtitles.

Videos are found by videoID (<videoID>.mp4, anywhere under --videos, e.g. the unpacked videos_chunked_*.zip) and
linked one by one into data/benchmarks/videomme/videos/.

Needs pyarrow (not in .venv; the system python3 has it):
  python3 -I VideoJevOpenQA/prepare_videomme.py
  python3 -I VideoJevOpenQA/prepare_videomme.py --parquet /path/to/test-00000-of-00001.parquet --videos /path/to/videos
"""
import argparse
from collections import Counter
import glob
import json
from pathlib import Path

import pyarrow.parquet as pq

PARQUET = '/mnt/SSD2/huggingface/hub/datasets--lmms-lab--Video-MME/snapshots/*/videomme/test-00000-of-00001.parquet'
VIDEOS = '/mnt/SSD2/huggingface/videomme'
DURATIONS = ('short', 'medium', 'long')


def main():
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--parquet', default=PARQUET, help='Video-MME parquet (a glob is fine)')
    parser.add_argument('--videos', default=VIDEOS, help='Folder with the unpacked .mp4 files (searched recursively)')
    parser.add_argument('--out', default=str(root / 'data/benchmarks/videomme'))
    args = parser.parse_args()

    parquets = sorted(glob.glob(args.parquet))
    if len(parquets) != 1:
        raise SystemExit(f'expected one parquet matching {args.parquet}, found {parquets or "none"}')
    source = pq.read_table(parquets[0]).to_pylist()
    if (len(source) != 2700 or len({r['question_id'] for r in source}) != 2700
            or Counter(r['duration'] for r in source) != {d: 900 for d in DURATIONS}
            or len({r['videoID'] for r in source}) != 900):
        raise SystemExit('expected the 2700 Video-MME questions on 900 videos, 900 per duration group')

    found = {}
    for p in Path(args.videos).rglob('*.mp4'):
        found.setdefault(p.stem, p.resolve())
    missing = sorted({r['videoID'] for r in source} - set(found))
    if missing:
        raise SystemExit(f'{len(missing)} videos missing under {args.videos}, e.g. {missing[:5]}')

    rows = []
    for r in source:
        options = list(r['options'])
        if (len(options) != 4 or r['answer'] not in 'ABCD' or len(r['answer']) != 1
                or not all(o.startswith(f'{chr(65 + i)}. ') for i, o in enumerate(options))):
            raise SystemExit(f'malformed question {r["question_id"]}')
        rows.append(dict(
            id=f'videomme/{r["question_id"]}', question_id=r['question_id'], task='choice',
            video_key=f'videomme/{r["videoID"]}', video_path=f'videos/{r["videoID"]}.mp4',
            query=r['question'].strip(), options=options, answer_index=ord(r['answer']) - 65,
            source='Video-MME', split='test', duration_group=r['duration'], domain=r['domain'],
            video_sub_category=r['sub_category'], task_type=r['task_type'],
            question_type=[r['duration'], r['task_type']]))

    out = Path(args.out)
    links = out / 'videos'
    links.mkdir(parents=True, exist_ok=True)
    for vid in sorted({r['videoID'] for r in source}):
        link = links / f'{vid}.mp4'
        if link.is_symlink() or link.exists():
            if link.resolve() != found[vid]:
                raise SystemExit(f'{link} already points to {link.resolve()}, not {found[vid]}')
        else:
            link.symlink_to(found[vid])
    (out / 'questions.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    print(f'{len(rows)} questions, {len({r["video_key"] for r in rows})} videos -> {out / "questions.jsonl"}')


if __name__ == '__main__':
    main()
