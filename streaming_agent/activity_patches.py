"""Sparse, model-addressed activity entries; the harness owns frame/time routing."""
import copy
import hashlib
import json

from .evidence_store import finite_time, packed


def _key(text):
    return ' '.join(text.casefold().split())


class ActivityIdPatches:
    def activity_patch_plan(self, session, records, reviewed, cutoff):
        from .window_memory import RECORD_SCHEMA
        from .protocol_errors import schema_issues, describe_issues
        ordered = sorted(reviewed, key=lambda f: (f['video_time'], f['id']))
        if not ordered:
            raise ValueError('An activity review requires observed camera frames')
        positions = {f['id']: i for i, f in enumerate(ordered)}
        known = {r[0] for r in self.db.execute(
            'SELECT id FROM am_activities WHERE session=? AND available_at<=?', (session, cutoff))}
        starts = {}
        for index, patch in enumerate(records):
            issues = schema_issues(RECORD_SCHEMA, patch, ('memory', index))
            if issues:
                raise ValueError(describe_issues(issues))
            ident = patch['id']
            if ident in known:
                if 'from_frame' in patch:
                    raise ValueError(f'memory[{index}] {ident}: existing IDs keep their timeline; omit from_frame')
                continue
            if any(self.db.execute(f'SELECT 1 FROM {table} WHERE session=? AND id=?',
                                  (session, ident)).fetchone()
                   for table in ['am_places', 'am_interactions', 'am_entities']):
                raise ValueError(f'memory[{index}] {ident}: choose an activity ID distinct from other record IDs')
            first = patch.get('from_frame', ordered[0]['id'])
            if first not in positions:
                raise ValueError(f'memory[{index}].from_frame must be an observed original inside this review')
            if ident in starts and 'from_frame' not in patch:
                continue
            if ident in starts and starts[ident] != first:
                raise ValueError(f'memory[{index}] {ident}: one new activity has one start frame')
            starts[ident] = first
        timeline = sorted(starts.items(), key=lambda pair: positions[pair[1]])
        if len({fid for _, fid in timeline}) != len(timeline):
            raise ValueError('New activity IDs need distinct from_frame values; only one may omit it')
        if self._current(session, cutoff) is None and (not timeline or positions[timeline[0][1]] != 0):
            raise ValueError('The first review needs an activity covering its first frame; omit from_frame on that entry')
        return ordered, timeline

    def _patch_activity_value(self, session, ident, cutoff):
        row = self.db.execute('SELECT * FROM am_activities WHERE session=? AND id=? AND available_at<=?',
                              (session, ident, cutoff)).fetchone()
        if row is None:
            raise ValueError(f'Unknown activity ID {ident}')
        value = dict(row)
        label = self.db.execute('SELECT label FROM am_labels WHERE session=? AND activity_id=? AND available_at<=? ORDER BY seq DESC LIMIT 1',
                                (session, ident, cutoff)).fetchone()
        if label:
            value['label'] = label[0]
        place = self.db.execute('SELECT place_id FROM am_place_versions WHERE session=? AND activity_id=? AND available_at<=? ORDER BY seq DESC LIMIT 1',
                                (session, ident, cutoff)).fetchone()
        if place:
            value['place_id'] = place[0]
        return value

    def _activity_frame_owner(self, session, timestamp, cutoff):
        row = self.db.execute('SELECT activity_id FROM am_marks WHERE session=? AND ts<=? AND available_at<=? ORDER BY ts DESC,seq DESC LIMIT 1',
                              (session, timestamp, cutoff)).fetchone()
        return row[0] if row else None

    def _apply_activity_patch(self, session, patch, frames, cutoff, *, created=False, archive_end=None):
        ident = patch['id']
        current = self._patch_activity_value(session, ident, cutoff)
        changes = []
        if 'activity' in patch and patch['activity'].strip() != current['label']:
            if created:
                self.db.execute('UPDATE am_activities SET label=? WHERE session=? AND id=?',
                                (patch['activity'].strip(), session, ident))
            else:
                self.db.execute('INSERT INTO am_labels(session,activity_id,label,available_at) VALUES(?,?,?,?)',
                                (session, ident, patch['activity'].strip(), cutoff))
            changes.append('activity')
        if 'place' in patch:
            place = self._place(session, patch['place'], cutoff)
            if place != current['place_id']:
                if created:
                    self.db.execute('UPDATE am_activities SET place_id=? WHERE session=? AND id=?', (place, session, ident))
                else:
                    self.db.execute('INSERT INTO am_place_versions(session,activity_id,place_id,available_at) VALUES(?,?,?,?)',
                                    (session, ident, place, cutoff))
                changes.append('place')
        last_owned = self.db.execute('''SELECT f.ts FROM am_frames f
            WHERE f.session=? AND f.reviewed_at<=? AND f.ts>=?
            AND (SELECT m.activity_id FROM am_marks m
                 WHERE m.session=f.session AND m.ts<=f.ts AND m.available_at<=?
                 ORDER BY m.ts DESC,m.seq DESC LIMIT 1)=?
            ORDER BY f.ts DESC,f.frame_id DESC LIMIT 1''',
            (session, cutoff, current['start'], cutoff, ident)).fetchone()
        if last_owned is None:
            raise ValueError(f'Activity {ident} has no observed frame ownership')
        end = last_owned[0]
        interactions = []
        for fact in patch.get('interactions', []):
            reps = list(fact['representative_frame_ids'])
            evidence = [self._reference(session, fid, frames, cutoff) for fid in reps]
            if any(self._activity_frame_owner(session, f['video_time'], cutoff) != ident for f in evidence):
                raise ValueError(f'Activity {ident}: representative frames must belong to this activity; keep its ID and choose its observed originals')
            text = fact['text'].strip()
            match = None
            for row in self.db.execute('''SELECT i.* FROM am_interactions i JOIN am_interaction_refs r
                ON i.session=r.session AND i.id=r.interaction_id
                WHERE i.session=? AND i.activity_id=? AND r.from_frame IS NULL AND r.through_frame IS NULL''',
                (session, ident)):
                previous = self._representatives(session, row['id'], cutoff)
                if _key(row['text']) == _key(text) and (set(previous) & set(reps) or previous == reps):
                    match = row
                    break
            anchor = end if archive_end is None else archive_end
            left = min((f['video_time'] for f in evidence), default=anchor)
            right = max((f['video_time'] for f in evidence), default=anchor)
            if match:
                iid = match['id']
                old = self._interaction(session, iid, cutoff)
                if text != old['text'] or reps != self._representatives(session, iid, cutoff):
                    self.db.execute('INSERT INTO am_interaction_versions(session,interaction_id,text,end,through_frame,available_at) VALUES(?,?,?,?,NULL,?)',
                                    (session, iid, text, right, cutoff))
                    self._set_representatives(session, iid, reps, cutoff)
                    interactions.append(iid)
            else:
                iid = self._id(session, 'interaction')
                self.db.execute('INSERT INTO am_interactions VALUES(?,?,?,?,?,?,?,?)',
                                (session, iid, ident, text, right, cutoff, left, right))
                self.db.execute('INSERT INTO am_interaction_refs VALUES(?,?,NULL,NULL)', (session, iid))
                self._set_representatives(session, iid, reps, cutoff)
                interactions.append(iid)
        if interactions:
            changes.append('interactions')
        entities = []
        for item in patch.get('entities', []):
            ref = self._reference(session, item['frame_id'], frames, cutoff)
            if ref['video_time'] > end:
                raise ValueError(f'Activity {ident}: an entity reference cannot be later than its activity')
            name = item['name'].strip()
            entity = next((r for r in self.db.execute('SELECT * FROM am_entities WHERE session=? AND available_at<=?',
                           (session, cutoff)) if _key(r['label']) == _key(name)), None)
            eid = entity['id'] if entity else self._id(session, 'entity')
            if entity is None:
                self.db.execute('INSERT INTO am_entities VALUES(?,?,?,?)', (session, eid, name, cutoff))
            mention = self.db.execute('INSERT OR IGNORE INTO am_mentions VALUES(?,?,?,?,?)',
                                      (session, ident, eid, ref['video_time'], cutoff)).rowcount
            view = self.db.execute('INSERT OR IGNORE INTO am_entity_frames VALUES(?,?,?,?,?,?)',
                                   (session, ident, eid, item['frame_id'], ref['video_time'], cutoff)).rowcount
            if mention or view:
                entities.append(eid)
        if entities:
            changes.append('entities')
        if not changes and archive_end is None:
            raise ValueError(f'Activity {ident}: this patch makes no addition/change. Omit this ID instead of repeating its description, facts or empty lists')
        return {'activity_id': ident, 'changed_fields': changes,
                'interaction_ids': interactions, 'entity_ids': entities}

    def commit_activity_patches(self, session, records, frames, reviewed, cutoff, operation_id,
                                capture_times=None, *, scoped_archive=False):
        """Apply content by ID, and route only genuinely new activity occurrences."""
        from .window_memory import normalize_records
        records, _ = normalize_records(records)
        cutoff = finite_time(cutoff)
        fingerprint = hashlib.sha256(packed([records, [f['id'] for f in reviewed], cutoff]).encode()).hexdigest()
        with self.atomic():
            old = self.db.execute('SELECT * FROM am_receipts WHERE session=? AND operation_id=?',
                                  (session, operation_id)).fetchone()
            if old:
                if old['fingerprint'] != fingerprint:
                    raise ValueError('Window operation identity reused for different content')
                return json.loads(old['result'])
            if scoped_archive:
                ordered, timeline = reviewed, []
            else:
                ordered, timeline = self.activity_patch_plan(session, records, reviewed, cutoff)
                self.observe_frames(session, ordered, cutoff, capture_times)
                self.db.executemany('UPDATE am_frames SET reviewed_at=coalesce(reviewed_at,?) WHERE session=? AND frame_id=?',
                                    [(cutoff, session, f['id']) for f in ordered])
            by_id = {f['id']: f for f in ordered}
            for ident, fid in timeline:
                start = by_id[fid]['video_time']
                self.db.execute('INSERT INTO am_activities VALUES(?,?,?,?,?,?)', (session, ident, None, '', start, cutoff))
                self.db.execute('INSERT INTO am_marks(session,ts,activity_id,available_at,batch_start,batch_end) VALUES(?,?,?,?,?,?)',
                                (session, start, ident, cutoff, ordered[0]['video_time'], ordered[-1]['video_time']))
            fresh = {ident for ident, _ in timeline}
            results = []
            archive_end = ordered[-1]['video_time'] if scoped_archive else None
            for patch in records:
                results.append(self._apply_activity_patch(session, patch, frames, cutoff,
                    created=patch['id'] in fresh, archive_end=archive_end))
                fresh.discard(patch['id'])
            if not scoped_archive:
                self._refresh_times(session, cutoff)
            result = {'window_id': operation_id, 'records': results,
                      'reviewed_frame_ids': [f['id'] for f in ordered],
                      'active_activity_id': self._current(session, cutoff),
                      'storage_committed': True, 'index': {'status': 'pending'}, 'time': cutoff}
            self.db.execute('INSERT INTO am_receipts VALUES(?,?,?,?)',
                            (session, operation_id, fingerprint, packed(result)))
            return result

    def activity_write_state(self, session, cutoff):
        """Only the active entry's full content; old IDs remain in the overview/tools."""
        graph = self._snapshot(session, cutoff)
        ident = self._current(session, cutoff)
        node = graph['nodes'].get(ident)
        entries = []
        if node:
            entry = self._entry(graph, node)
            entries.append({key: copy.deepcopy(entry[key]) for key in ['id', 'place', 'activity', 'interactions', 'entities']})
            entries[-1]['interactions'] = [{key: copy.deepcopy(fact[key]) for key in ['text', 'representative_frame_ids']}
                                          for fact in entry['interactions']]
            entries[-1]['entities'] = [{key: copy.deepcopy(entity[key]) for key in ['name', 'frame_ids']}
                                      for entity in entry['entities']]
        return {'active_id': ident, 'activities': entries}
