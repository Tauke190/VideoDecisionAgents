"""Write data/benchmarks/mlvu/questions.jsonl (MLVU-Dev, 2174 multiple-choice questions, 1122 videos) for UHS.

Reads the lmms-eval MLVU-Dev parquet (sy1998/MLVU_dev, the seven multiple-choice tasks) and writes rows in the
LVBench format hierarchical_videosiah.py reads: query (the question without its embedded '(A) ...' options),
options 'A. text', answer_index (from the parquet's answer letter, so repeated candidate texts keep their published
letter), question_type [task_type] (-> sub_category, the per-task accuracies M-Avg averages), video_path relative
to the questions file. Links data/benchmarks/mlvu/videos to the unpacked videos.

Needs pyarrow (not in .venv; the system python3 has it):
  python3 -I VideoJevOpenQA/prepare_mlvu.py
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import pyarrow.parquet as pq

PARQUET = ('/mnt/SSD2/huggingface/hub/datasets--sy1998--MLVU_dev/snapshots/'
           '96207eb9aa7101e2a495dd147684a7e618c79e12/mlvu/test-00000-of-00001.parquet')
TASK_COUNTS = dict(plotQA=539, needle=355, ego=352, count=206, order=259, anomaly_reco=200, topic_reasoning=263)


def main():
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--parquet', default=PARQUET)
    parser.add_argument('--videos', default='/mnt/SSD2/huggingface/mlvu', help='Folder with the unpacked .mp4 files')
    parser.add_argument('--out', default=str(root / 'data/benchmarks/mlvu'))
    args = parser.parse_args()

    source = pq.read_table(args.parquet).to_pylist()
    if len(source) != 2174 or Counter(r['task_type'] for r in source) != TASK_COUNTS:
        raise SystemExit('expected the 2174 MLVU-Dev questions over seven tasks')
    videos = Path(args.videos)
    missing = sorted({r['video_name'] for r in source if not (videos / r['video_name']).is_file()})
    if missing:
        raise SystemExit(f'{len(missing)} videos missing in {videos}, e.g. {missing[:5]}')

    rows = []
    for r in source:
        query = re.split(r'\n\(A\)', r['question'], maxsplit=1)[0].strip()
        if not query or len(r['candidates']) < 2 or r['answer'] not in 'ABCDEFGH'[:len(r['candidates'])]:
            raise SystemExit(f'malformed question {r["question_id"]}')
        rows.append(dict(
            id=f'mlvu/{r["question_id"]}', question_id=r['question_id'], task='choice',
            video_key=f'mlvu/{Path(r["video_name"]).stem}', video_path=f'videos/{r["video_name"]}',
            duration=r['duration'], query=query,
            options=[f'{chr(65 + i)}. {c}' for i, c in enumerate(r['candidates'])],
            answer_index=ord(r['answer']) - 65, source='MLVU', split='dev',
            task_type=r['task_type'], question_type=[r['task_type']]))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    link = out / 'videos'
    if link.is_symlink() or link.exists():
        if link.resolve() != videos.resolve():
            raise SystemExit(f'{link} already points to {link.resolve()}, not {videos}')
    else:
        link.symlink_to(videos.resolve())
    (out / 'questions.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    print(f'{len(rows)} questions, {len({r["video_key"] for r in rows})} videos -> {out / "questions.jsonl"}')


if __name__ == '__main__':
    main()
