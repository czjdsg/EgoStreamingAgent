"""Summarize HubEgo's released catalog and pick three small cross-day samples."""

from collections import Counter, defaultdict
from datetime import timedelta
import json
from pathlib import Path
import statistics
import sys


WORK = Path(__file__).resolve().parent
OUT = WORK.parent / 'outputs' / 'hubego-100k'
P07 = WORK.parent / 'outputs' / 'hd-epic-p07-full27b-0_3eo_g0' / 'source-plan.json'
sys.path.insert(0, str(WORK / 'hubego-python'))
import duckdb


def consecutive_triples(dates):
    for start in sorted(dates):
        triple = (start, start + timedelta(days=1), start + timedelta(days=2))
        if all(date in dates for date in triple):
            yield triple


def summarize(rows, threshold):
    people = defaultdict(dict)
    for person, date, count, seconds in rows:
        people[person][date] = (count, seconds)
    histogram = Counter(len(days) for days in people.values())
    triples = {person: list(consecutive_triples(days)) for person, days in people.items() if len(days) >= 3}
    p07_matches = [person for person, options in triples.items()
                   if any(sum(people[person][date][1] for date in dates) >= threshold for dates in options)]
    per_day = [seconds / 60 for clips in people.values() if len(clips) >= 3 for _, seconds in clips.values()]
    stats = {
        'contributors': len(people),
        'distinct_days_histogram': dict(sorted(histogram.items())),
        'at_least_2_days': sum(n for days, n in histogram.items() if days >= 2),
        'at_least_3_days': sum(n for days, n in histogram.items() if days >= 3),
        'at_least_3_consecutive_days': sum(bool(options) for options in triples.values()),
        'three_consecutive_days_at_least_p07_total': len(p07_matches),
        'median_minutes_per_day_for_people_with_3_plus_days': round(statistics.median(per_day), 2) if per_day else None,
    }
    return people, stats


def choose_samples(con, household):
    rows = con.sql('''
        SELECT c.contributor_id, CAST(c.recorded_date AS DATE) AS capture_date, c.task,
               c.episode_index, c.duration_s, c.time_of_day, c.video_path, c.video_bytes,
               c.recording_start_s, c.recording_end_s, a.description, a.task_instruction,
               a.action_family, a.difficulty, a.environment, c.hands_share
        FROM catalog c JOIN annotations a USING (episode_index)
        WHERE a.environment = 'Household' AND c.video_bytes BETWEEN 1 AND 99614720
          AND c.contributor_id IS NOT NULL AND c.recorded_date IS NOT NULL
        ORDER BY c.video_bytes, c.episode_index
    ''').fetchall()
    grouped = defaultdict(dict)
    for person, date, task, *rest in rows:
        if len(household[person]) >= 3:
            grouped[(person, task)].setdefault(date, rest)
    options = [(sum(household[person][date][1] for date in dates), person, task, dates, clips)
               for (person, task), clips in grouped.items() for dates in consecutive_triples(clips)]
    if not options:
        # The recordings can cover separate dates without covering consecutive days.
        options = [(sum(household[person][date][1] for date in dates), person, task, dates, clips)
                   for (person, task), clips in grouped.items() if len(dates := sorted(clips)[:3]) == 3]
    if not options:
        raise ValueError('No three-day household example matches the sample size limits')
    seconds, person, task, dates, clips = max(options, key=lambda item: item[0])
    cols = ['episode_index', 'duration_s', 'time_of_day', 'video_path', 'video_bytes', 'recording_start_s',
            'recording_end_s', 'description', 'task_instruction', 'action_family', 'difficulty', 'environment', 'hands_share']
    return {
        'contributor_id': person,
        'task': task,
        'household_total_minutes_on_selected_days': round(seconds / 60, 2),
        'samples': [dict(zip(cols, clips[date])) | {'date': date.isoformat(),
                     'household_minutes_on_this_date': round(household[person][date][1] / 60, 2),
                     'household_episodes_on_this_date': household[person][date][0]} for date in dates],
    }


def main():
    revision = sys.argv[1]
    if len(revision) != 40 or any(char not in '0123456789abcdef' for char in revision):
        raise ValueError('Expected the exact downloaded dataset revision')
    conn = duckdb.connect()
    for name in ('catalog', 'annotations'):
        conn.read_parquet(str(OUT / f'{name}.parquet')).create_view(name)
    count = conn.sql('''
        SELECT count(*), count(DISTINCT episode_index), count(DISTINCT contributor_id),
               count(*) FILTER (WHERE TRY_CAST(recorded_date AS DATE) IS NULL),
               min(recorded_date), max(recorded_date), count(*) FILTER (WHERE duration_s > 128),
               count(DISTINCT recording_id), sum(duration_s), sum(video_bytes)
        FROM catalog
    ''').fetchall()[0]
    annotations = conn.sql('SELECT count(*), count(DISTINCT episode_index) FROM annotations').fetchall()[0]
    if count[0] != count[1] or annotations != (count[0], count[0]):
        raise ValueError('Catalog and annotation rows do not have one row per episode')
    date_plan = json.loads(P07.read_text(encoding='utf-8'))
    p07_seconds = sum(v['seconds'] for day in date_plan.values() for v in day)
    fields = 'c.contributor_id, CAST(c.recorded_date AS DATE), count(*), sum(c.duration_s)'
    condition = 'c.contributor_id IS NOT NULL AND TRY_CAST(c.recorded_date AS DATE) IS NOT NULL'
    full = conn.sql(f'SELECT {fields} FROM catalog c WHERE {condition} GROUP BY 1, 2').fetchall()
    subset = conn.sql(f'''SELECT {fields} FROM catalog c JOIN annotations a USING (episode_index)
                          WHERE {condition} AND a.environment = 'Household' GROUP BY 1, 2''').fetchall()
    _, full_stats = summarize(full, p07_seconds)
    household, household_stats = summarize(subset, p07_seconds)
    print(json.dumps({'catalog': dict(zip(['episodes','unique_episode_ids','unique_contributors','missing_dates',
          'first_date','last_date','videos_over_128_seconds','recordings','retained_seconds','video_bytes'],count)),
          'p07_reference_seconds': round(p07_seconds, 2), 'full_release': full_stats, 'household': household_stats}, ensure_ascii=False))
    plan = choose_samples(conn, household) | {'revision': revision}
    (OUT / 'sample-plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(plan, ensure_ascii=False))


if __name__ == '__main__':
    main()
