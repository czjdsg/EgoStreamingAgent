"""Small semantic evidence views, with explicit expansion of archived interactions."""
import json

from .real_time import iso
from .activity_schema import MAX_IMAGE_READ, DEFAULT_ACTIVITY_IMAGE_READ


REPRESENTATIVE_TABLE = '''CREATE TABLE IF NOT EXISTS am_representative_versions(
    seq INTEGER PRIMARY KEY AUTOINCREMENT, session TEXT, interaction_id TEXT,
    frame_ids TEXT, available_at REAL)'''


class ActivityEvidence:
    def _representatives(self, session, interaction_id, cutoff):
        # Historical, read-only replay databases have no selections. Never
        # fabricate model choices by backfilling endpoints or uniform samples.
        if not self.db.execute("SELECT 1 FROM sqlite_master WHERE name='am_representative_versions'").fetchone():
            return []
        row = self.db.execute('''SELECT frame_ids FROM am_representative_versions
            WHERE session=? AND interaction_id=? AND available_at<=?
            ORDER BY available_at DESC,seq DESC LIMIT 1''', (session, interaction_id, cutoff)).fetchone()
        return json.loads(row[0]) if row else []

    def _set_representatives(self, session, interaction_id, ids, cutoff):
        self.db.execute(REPRESENTATIVE_TABLE)
        current = self.db.execute('''SELECT frame_ids FROM am_representative_versions
            WHERE session=? AND interaction_id=? ORDER BY seq DESC LIMIT 1''', (session, interaction_id)).fetchone()
        if current is None or json.loads(current[0]) != ids:
            self.db.execute('''INSERT INTO am_representative_versions
                (session,interaction_id,frame_ids,available_at) VALUES(?,?,?,?)''',
                (session, interaction_id, json.dumps(ids), cutoff))

    def _evidence_rows(self, session, *, cutoff, interaction=None, entity_id=None, activity_id=None):
        columns = {r[1] for r in self.db.execute('PRAGMA table_info(am_frames)')}
        reviewed = ' AND f.reviewed_at<=?' if 'reviewed_at' in columns else ''
        params = [session, cutoff, cutoff]
        if reviewed:
            params.append(cutoff)
        query = '''SELECT DISTINCT f.frame_id,f.ts,f.captured_at FROM am_frames f
            WHERE f.session=? AND f.ts<=? AND f.available_at<=?''' + reviewed
        if interaction is not None:
            if interaction.get('from_frame') is not None:
                query += ' AND f.ts>=? AND f.ts<=?'
                params.extend([interaction['batch_start'], interaction['batch_end']])
        if interaction is not None or activity_id is not None:
            # Ownership is causal and can differ across later timeline versions.
            query += ''' AND (SELECT m.activity_id FROM am_marks m
                WHERE m.session=f.session AND m.ts<=f.ts AND m.available_at<=?
                ORDER BY m.ts DESC,m.seq DESC LIMIT 1)=?'''
            params.extend([cutoff, activity_id if activity_id is not None else interaction['activity_id']])
        if entity_id is not None:
            query += ''' AND EXISTS(SELECT 1 FROM am_entity_frames e
                WHERE e.session=f.session AND e.frame_id=f.frame_id
                AND e.entity_id=? AND e.available_at<=?)'''
            params.extend([entity_id, cutoff])
        return [dict(r) for r in self.db.execute(query + ' ORDER BY f.ts,f.frame_id', params)]

    def _evidence_time(self, rows, start=None, end=None):
        if start is None and rows:
            start, end = rows[0]['ts'], rows[-1]['ts']
        value = {'video': {'start': start, 'end': end}}
        captured = [r['captured_at'] for r in rows if r['captured_at'] is not None]
        if captured:
            value.update(absolute={'start': iso(min(captured), self.clock['zone']),
                                   'end': iso(max(captured), self.clock['zone'])},
                         source=self.clock['source'])
        return value

    def _interaction_evidence(self, session, ident, cutoff, known_ids=None):
        if known_ids is not None and ident not in known_ids:
            raise ValueError('Use an interaction ID returned by memory retrieval or active state')
        row = self._interaction(session, ident, cutoff)
        if row is None:
            raise ValueError('Unknown or future interaction ID')
        rows = self._evidence_rows(session, cutoff=cutoff, interaction=row)
        if row['from_frame'] is None and row['through_frame'] is None:
            reps=self._representatives(session,ident,cutoff)
            return {'id':ident,'text':row['text'],'activity_id':row['activity_id'],
                'representative_frame_ids':reps,'frame_count':len(reps),
                'evidence_type':'representative_frames'},rows
        value = {'id': ident, 'text': row['text'],
                 'time': self._evidence_time(rows, row['batch_start'], row['batch_end']),
                 'from_frame': row['from_frame'], 'through_frame': row['through_frame'],
                 'representative_frame_ids': self._representatives(session, ident, cutoff),
                 'frame_count': len(rows), 'ongoing': ident == self._active_interaction(session, cutoff)}
        return value, rows

    def _entity_evidence(self, session, ident, cutoff, known_ids=None):
        if known_ids is not None and ident not in known_ids:
            raise ValueError('Use an entity ID returned by memory retrieval')
        row = self.db.execute('SELECT * FROM am_entities WHERE session=? AND id=? AND available_at<=?',
                              (session, ident, cutoff)).fetchone()
        if row is None:
            raise ValueError('Unknown or future entity ID')
        rows = self._evidence_rows(session, cutoff=cutoff, entity_id=ident)
        return {'id': ident, 'name': row['label'], 'reference_frame_count': len(rows)}, rows

    def _activity_record(self, session, ident, cutoff, known_ids=None):
        if known_ids is not None and ident not in known_ids:
            raise ValueError('Use an activity ID returned by retrieval, the activity overview or active state')
        row = self.db.execute('SELECT id,label FROM am_activities WHERE session=? AND id=? AND available_at<=?',
                              (session, ident, cutoff)).fetchone()
        if row is None:
            raise ValueError('Unknown or future activity ID')
        label = self.db.execute('SELECT label FROM am_labels WHERE session=? AND activity_id=? AND available_at<=? ORDER BY seq DESC LIMIT 1',
                                (session, ident, cutoff)).fetchone()
        return {'id': ident, 'activity': label[0] if label else row['label']}

    def _attach_evidence(self, session, ids, cutoff, exclude_frame_ids, image_budget):
        ids = list(dict.fromkeys(ids))
        visible = set(exclude_frame_ids)
        already = [fid for fid in ids if fid in visible]
        unseen = [fid for fid in ids if fid not in visible]
        budget = min(MAX_IMAGE_READ, image_budget if image_budget is not None else MAX_IMAGE_READ)
        # Select BEFORE opening any file; a long event never causes all of its
        # archived pictures to be loaded merely to return three representatives.
        selected, deferred = unseen[:budget], unseen[budget:]
        frames, unavailable = [], []
        for fid in selected:
            try:
                frames.append(self._frame(session, fid, cutoff))
            except ValueError:
                unavailable.append(fid)
        return {'frames': frames, 'returned_frame_ids': [f['id'] for f in frames],
                'already_visible_frame_ids': already, 'deferred_frame_ids': deferred,
                'not_archived_frame_ids': unavailable, 'images_truncated': bool(deferred)}

    @staticmethod
    def _uniform(rows, count):
        if len(rows) <= count:
            return rows
        if count == 1:
            return [rows[len(rows) // 2]]
        return [rows[round(i * (len(rows) - 1) / (count - 1))] for i in range(count)]

    async def inspect(self, session_id, arguments, cutoff, *, frames=(), known_ids=None,
                      image_budget=None, archive_cutoff=None, exclude_frame_ids=(),
                      exclude_observation_ids=(), **ignored):
        # Callers pass ALL_HISTORY explicitly; the public wrapper supplies it.
        self.validate_call('memory_inspect', session_id, arguments, frames, cutoff, known_ids)
        read_cutoff, visibility = self._scope(cutoff, archive_cutoff)
        if read_cutoff is None:
            return {'frames': [], 'returned_frame_ids': [], 'coverage': 'no_archived_history', **visibility}
        if 'activity_id' in arguments:
            value = self._activity_record(session_id, arguments['activity_id'], read_cutoff, known_ids)
            rows = self._evidence_rows(session_id, cutoff=read_cutoff, activity_id=value['id'])
            resolved = self._resolve_time(session_id, arguments['time'], cutoff) if arguments.get('time') else None
            if resolved:
                field = 'captured_at' if resolved['basis'] == 'absolute' else 'ts'
                rows = [row for row in rows if row[field] is not None and resolved['start'] <= row[field] <= resolved['end']]
            visible = set(exclude_frame_ids)
            unseen = [row for row in rows if row['frame_id'] not in visible]
            limit = min(arguments.get('limit', DEFAULT_ACTIVITY_IMAGE_READ),
                        image_budget if image_budget is not None else MAX_IMAGE_READ, MAX_IMAGE_READ)
            selected = self._uniform(unseen, limit)
            attached = self._attach_evidence(session_id, [row['frame_id'] for row in selected], read_cutoff, (), limit)
            return {'activity': value, 'time': self._evidence_time(rows),
                    'selection': 'uniform_activity_frames', 'frames_in_range': len(rows),
                    'already_visible_count': len(rows)-len(unseen),
                    'remaining_frame_count': len(unseen)-len(selected),
                    **({'resolved_time': resolved} if resolved else {}), **attached, **visibility}
        if 'interaction_id' in arguments:
            if 'limit' in arguments or 'time' in arguments:
                return await self.expand(session_id, {**arguments, 'limit': arguments.get('limit', 8)},
                    cutoff, frames=frames, known_ids=known_ids, image_budget=image_budget,
                    archive_cutoff=archive_cutoff, exclude_frame_ids=exclude_frame_ids,
                    exclude_observation_ids=exclude_observation_ids)
            value, rows = self._interaction_evidence(session_id, arguments['interaction_id'], read_cutoff, known_ids)
            result = {'interaction': value, 'selection': 'model_representatives',
                      'remaining_frame_count': len({r['frame_id'] for r in rows}
                          - set(exclude_frame_ids) - set(value['representative_frame_ids']))}
            ids = value['representative_frame_ids']
            if not ids:
                result['note'] = ('No representative frames were recorded; use memory_inspect with this interaction_id and limit to view its activity context.'
                    if value.get('evidence_type')=='representative_frames' else
                    'No representative frames were recorded for this interaction; specify limit in memory_inspect to view its archived context.')
        else:
            value, rows = self._entity_evidence(session_id, arguments['entity_id'], read_cutoff, known_ids)
            fid = arguments.get('frame_id', rows[-1]['frame_id'] if rows else None)
            ids = [fid] if fid is not None else []
            result = {'entity': {**value, 'frame_id': fid}, 'selection': 'cited_entity_view'}
        return {**result, **self._attach_evidence(session_id, ids, read_cutoff, exclude_frame_ids, image_budget), **visibility}

    async def expand(self, session_id, arguments, cutoff, *, frames=(), known_ids=None,
                     image_budget=None, archive_cutoff=None, exclude_frame_ids=(),
                     exclude_observation_ids=(), **ignored):
        """Internal context-selection adapter, retained for older Python callers."""
        self.validate_call('memory_expand', session_id, arguments, frames, cutoff, known_ids)
        resolved = self._resolve_time(session_id, arguments['time'], cutoff) if arguments.get('time') else None
        read_cutoff, visibility = self._scope(cutoff, archive_cutoff)
        if read_cutoff is None:
            return {'frames': [], 'returned_frame_ids': [], 'coverage': 'no_archived_history', **visibility}
        value, rows = self._interaction_evidence(session_id, arguments['interaction_id'], read_cutoff, known_ids)
        if resolved:
            field = 'captured_at' if resolved['basis'] == 'absolute' else 'ts'
            rows = [r for r in rows if r[field] is not None and resolved['start'] <= r[field] <= resolved['end']]
        visible = set(exclude_frame_ids)
        unseen = [r for r in rows if r['frame_id'] not in visible]
        limit = min(arguments.get('limit', 8), image_budget if image_budget is not None else MAX_IMAGE_READ, MAX_IMAGE_READ)
        representative_only=value.get('evidence_type')=='representative_frames'
        anchors=[self._reference(session_id,fid,(),read_cutoff)['video_time'] for fid in value['representative_frame_ids']] if representative_only else []
        if anchors:
            selected=sorted(unseen,key=lambda r:(min(abs(r['ts']-at) for at in anchors),r['ts'],r['frame_id']))[:limit]
            selected.sort(key=lambda r:(r['ts'],r['frame_id']))
        else:selected = self._uniform(unseen, limit)
        attached = self._attach_evidence(session_id, [r['frame_id'] for r in selected], read_cutoff, (), limit)
        scope=({'activity_id':value['activity_id'],'context_time':self._evidence_time(rows),
                'selection':'near_representatives' if anchors else 'uniform_activity_context',
                'note':'Additional frames are activity context, not a labelled continuous interaction interval.'}
               if representative_only else {'time':value['time'],'selection':'uniform_additional_frames'})
        return {'interaction_id': value['id'], **scope,
                'frames_in_range': len(rows), 'already_visible_count': len(rows) - len(unseen),
                'remaining_frame_count': len(unseen) - len(selected),
                **({'resolved_time': resolved} if resolved else {}), **attached, **visibility}
