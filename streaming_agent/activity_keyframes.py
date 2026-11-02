"""Window activity updates whose interaction facts select representative frames only."""
import hashlib
import json

from .evidence_store import packed


def _key(value):
    return ' '.join(value.casefold().split())


class ActivityKeyframes:
    def _commit_keyframe_segment(self,session,args,frames,segment,cutoff,operation_id,capture_times=None):
        """Keep activity ownership continuous; facts have evidence, not invented durations."""
        from .window_memory import LEGACY_RECORD_SCHEMA as RECORD_SCHEMA
        start,end=segment[0]['video_time'],segment[-1]['video_time']
        fingerprint=hashlib.sha256(packed([args,cutoff,[f['id'] for f in segment]]).encode()).hexdigest()
        with self.atomic():
            old=self.db.execute('SELECT * FROM am_receipts WHERE session=? AND operation_id=?',(session,operation_id)).fetchone()
            if old:
                if old['fingerprint']!=fingerprint:raise ValueError('Memory operation identity reused for different content')
                return [json.loads(old['result'])]
            self.observe_frames(session,segment,cutoff,capture_times)
            self.db.executemany('UPDATE am_frames SET reviewed_at=coalesce(reviewed_at,?) WHERE session=? AND frame_id=?',
                [(cutoff,session,f['id']) for f in segment])
            if args:self.validate_call('memory_record',session,args,frames,cutoff,record_schema=RECORD_SCHEMA)
            current_id=self._current(session,cutoff)
            graph=self._snapshot(session,cutoff);current=graph['nodes'].get(current_id)
            if current is None and ('activity' not in args or 'place' not in args):
                raise ValueError('Initialize activity and place; use place:null only if unknown')
            label=args.get('activity',current['label'] if current else None)
            if not label or _key(label) in {'unknown','unchanged','same','unclassified','同上','未知'}:
                raise ValueError('Describe the actual meaningful current activity')
            place=self._place(session,args['place'],cutoff) if 'place' in args else current.get('place_id')
            refine=bool(args.get('refine_activity'))
            if refine and (current is None or place!=current.get('place_id')):
                raise ValueError('Refinement keeps an existing activity in the same place')
            changed=current is None or place!=current.get('place_id') or _key(label)!=_key(current['label']) and not refine
            ident=current_id
            if changed:
                ident=self._id(session,'activity')
                self.db.execute('INSERT INTO am_activities VALUES(?,?,?,?,?,?)',(session,ident,place,label.strip(),start,cutoff))
                self.db.execute('INSERT INTO am_marks(session,ts,activity_id,available_at,batch_start,batch_end) VALUES(?,?,?,?,?,?)',
                    (session,start,ident,cutoff,start,end))
            elif refine and label!=current['label']:
                self.db.execute('INSERT INTO am_labels(session,activity_id,label,available_at) VALUES(?,?,?,?)',
                    (session,ident,label.strip(),cutoff))
            activity_start=self.db.execute('SELECT start FROM am_activities WHERE session=? AND id=?',(session,ident)).fetchone()[0]
            # Retire the old interval-based active interaction when continuing an
            # older checkpoint. New facts never inherit or extend that interval.
            if self._active_interaction(session,cutoff) is not None:
                self.db.execute('INSERT INTO am_interaction_state(session,interaction_id,available_at) VALUES(?,NULL,?)',(session,cutoff))
            interactions=[]
            for fact in args.get('interactions',[]):
                reps=list(fact['representative_frame_ids'])
                evidence=[self._reference(session,fid,frames,cutoff) for fid in reps]
                if any(not activity_start<=f['video_time']<=end for f in evidence):
                    first_owned=min((f for f in segment if f['video_time']>=activity_start),key=lambda f:f['video_time'])
                    raise ValueError('Interaction representative frames must belong to this activity '
                        f"(first owned frame {first_owned['id']!r}); use the NEXT observed frame after the preceding activity boundary, and no frame later than this segment end")
                text=fact['text'].strip();match=None
                for row in self.db.execute('''SELECT i.* FROM am_interactions i JOIN am_interaction_refs r
                    ON i.session=r.session AND i.id=r.interaction_id
                    WHERE i.session=? AND i.activity_id=? AND r.from_frame IS NULL AND r.through_frame IS NULL''',(session,ident)):
                    previous=self._representatives(session,row['id'],cutoff)
                    if _key(row['text'])==_key(text) and (set(previous)&set(reps) or previous==reps):
                        match=row;break
                left=min((f['video_time'] for f in evidence),default=end)
                right=max((f['video_time'] for f in evidence),default=end)
                if match:
                    iid=match['id']
                    self.db.execute('INSERT INTO am_interaction_versions(session,interaction_id,text,end,through_frame,available_at) VALUES(?,?,?,?,NULL,?)',
                        (session,iid,text,right,cutoff))
                else:
                    iid=self._id(session,'interaction')
                    self.db.execute('INSERT INTO am_interactions VALUES(?,?,?,?,?,?,?,?)',(session,iid,ident,text,right,cutoff,left,right))
                    # NULL endpoints identify representative-only facts. Legacy
                    # rows keep their explicit spans and remain readable as before.
                    self.db.execute('INSERT INTO am_interaction_refs VALUES(?,?,NULL,NULL)',(session,iid))
                self._set_representatives(session,iid,reps,cutoff);interactions.append(iid)
            entities=[]
            for item in args.get('entities',[]):
                fid=item['frame_id'];ref=self._reference(session,fid,frames,cutoff)
                if ref['video_time']>end:raise ValueError('Entity frame cannot be later than its activity segment')
                name=item['name'].strip()
                entity=next((r for r in self.db.execute('SELECT * FROM am_entities WHERE session=? AND available_at<=?',(session,cutoff)) if _key(r['label'])==_key(name)),None)
                eid=entity['id'] if entity else self._id(session,'entity')
                if not entity:self.db.execute('INSERT INTO am_entities VALUES(?,?,?,?)',(session,eid,name,cutoff))
                self.db.execute('INSERT OR IGNORE INTO am_mentions VALUES(?,?,?,?,?)',(session,ident,eid,ref['video_time'],cutoff))
                self.db.execute('INSERT OR IGNORE INTO am_entity_frames VALUES(?,?,?,?,?,?)',(session,ident,eid,fid,ref['video_time'],cutoff));entities.append(eid)
            self._refresh_times(session,cutoff)
            result={'recorded':True,'activity_id':ident,'interaction_ids':interactions,'entity_ids':entities,
                'time':cutoff,'review_range':[start,end],'time_owner':'harness','boundary_resolution':'window_segment_partition',
                'interaction_evidence':'representative_frames','activity_continues':True,
                'model_image_writes':False,'automatic_frames':len(segment),'storage_committed':True,'index':{'status':'pending'}}
            self.db.execute('INSERT INTO am_receipts VALUES(?,?,?,?)',(session,operation_id,fingerprint,packed(result)))
            return [result]
