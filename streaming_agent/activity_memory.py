"""Causal place/activity journal. Model patches are text-only; frames/times are owned here."""
from contextlib import contextmanager
import copy,hashlib,json,os,re

from .evidence_store import EvidenceStore,finite_time,packed
from .memory_images import decode_image
from .memory_values import normalized,terms
from .real_time import iso,memory_time_window
from .activity_evidence import ActivityEvidence,REPRESENTATIVE_TABLE
from .activity_keyframes import ActivityKeyframes
from .activity_patches import ActivityIdPatches

ALL_HISTORY=object()


def key(value):return ' '.join(value.casefold().split())
def cosine(a,b):return sum(x*y for x,y in zip(a,b)) if a and b and len(a)==len(b) else 0.


class ActivityMemory(ActivityIdPatches,ActivityKeyframes,ActivityEvidence,EvidenceStore):
    layout='place_activity'

    def __init__(self,directory,embedding=None,k=8,*,real_time_enabled=False,real_time_injection=False,timezone='Asia/Shanghai',clock_source='real'):
        super().__init__(directory,embedding,k)
        self.clock={'enabled':real_time_enabled,'inject':real_time_injection,'zone':timezone,'source':clock_source}
        self._savepoint_counter=0
        self.db.executescript('''
          CREATE TABLE IF NOT EXISTS am_ids(session TEXT,kind TEXT,n INTEGER,PRIMARY KEY(session,kind));
          CREATE TABLE IF NOT EXISTS am_places(session TEXT,id TEXT,label TEXT,available_at REAL,PRIMARY KEY(session,id));
          CREATE TABLE IF NOT EXISTS am_activities(session TEXT,id TEXT,place_id TEXT,label TEXT,start REAL,available_at REAL,PRIMARY KEY(session,id));
          CREATE TABLE IF NOT EXISTS am_labels(seq INTEGER PRIMARY KEY AUTOINCREMENT,session TEXT,activity_id TEXT,label TEXT,available_at REAL);
          CREATE TABLE IF NOT EXISTS am_place_versions(seq INTEGER PRIMARY KEY AUTOINCREMENT,session TEXT,activity_id TEXT,place_id TEXT,available_at REAL);
          CREATE TABLE IF NOT EXISTS am_marks(seq INTEGER PRIMARY KEY AUTOINCREMENT,session TEXT,ts REAL,activity_id TEXT,available_at REAL,batch_start REAL,batch_end REAL);
          CREATE TABLE IF NOT EXISTS am_interactions(session TEXT,id TEXT,activity_id TEXT,text TEXT,ts REAL,available_at REAL,batch_start REAL,batch_end REAL,PRIMARY KEY(session,id));
          CREATE TABLE IF NOT EXISTS am_entities(session TEXT,id TEXT,label TEXT,available_at REAL,PRIMARY KEY(session,id));
          CREATE TABLE IF NOT EXISTS am_mentions(session TEXT,activity_id TEXT,entity_id TEXT,ts REAL,available_at REAL,PRIMARY KEY(session,activity_id,entity_id));
          CREATE TABLE IF NOT EXISTS am_entity_frames(session TEXT,activity_id TEXT,entity_id TEXT,frame_id TEXT,ts REAL,available_at REAL,PRIMARY KEY(session,activity_id,entity_id,frame_id));
          CREATE TABLE IF NOT EXISTS am_interaction_refs(session TEXT,interaction_id TEXT,from_frame TEXT,through_frame TEXT,PRIMARY KEY(session,interaction_id));
          CREATE TABLE IF NOT EXISTS am_interaction_versions(seq INTEGER PRIMARY KEY AUTOINCREMENT,session TEXT,interaction_id TEXT,text TEXT,end REAL,through_frame TEXT,available_at REAL);
          CREATE INDEX IF NOT EXISTS am_interaction_history ON am_interaction_versions(session,interaction_id,available_at,seq);
          CREATE TABLE IF NOT EXISTS am_interaction_state(seq INTEGER PRIMARY KEY AUTOINCREMENT,session TEXT,interaction_id TEXT,available_at REAL);
          CREATE TABLE IF NOT EXISTS am_frames(session TEXT,frame_id TEXT,ts REAL,available_at REAL,captured_at REAL,reviewed_at REAL,PRIMARY KEY(session,frame_id));
          CREATE TABLE IF NOT EXISTS am_receipts(session TEXT,operation_id TEXT,fingerprint TEXT,result TEXT,PRIMARY KEY(session,operation_id));
          CREATE TABLE IF NOT EXISTS am_vectors(key TEXT PRIMARY KEY,vector TEXT);
          CREATE TABLE IF NOT EXISTS am_time_index(seq INTEGER PRIMARY KEY AUTOINCREMENT,session TEXT,activity_id TEXT,start REAL,end REAL,absolute_start REAL,absolute_end REAL,available_at REAL);
          CREATE INDEX IF NOT EXISTS am_time_relative ON am_time_index(session,start,end,available_at);
          CREATE INDEX IF NOT EXISTS am_time_absolute ON am_time_index(session,absolute_start,absolute_end,available_at);
          CREATE INDEX IF NOT EXISTS am_time_versions ON am_time_index(session,activity_id,available_at,seq);
        ''')
        if 'reviewed_at' not in {r[1] for r in self.db.execute('PRAGMA table_info(am_frames)')}:
            self.db.execute('ALTER TABLE am_frames ADD COLUMN reviewed_at REAL')
            self.db.execute('UPDATE am_frames SET reviewed_at=available_at')
        self.db.execute(REPRESENTATIVE_TABLE)
        self.db.execute('CREATE INDEX IF NOT EXISTS am_representative_history ON am_representative_versions(session,interaction_id,available_at,seq)')
        self.db.execute('CREATE INDEX IF NOT EXISTS am_frame_time ON am_frames(session,ts,available_at)')
        self.db.execute('CREATE INDEX IF NOT EXISTS am_mark_time ON am_marks(session,ts,seq)')

    @contextmanager
    def atomic(self):
        self._savepoint_counter+=1;name=f'am_txn_{self._savepoint_counter}'
        self.db.execute('SAVEPOINT '+name)
        try:yield
        except BaseException:
            self.db.execute('ROLLBACK TO '+name);self.db.execute('RELEASE '+name);raise
        else:self.db.execute('RELEASE '+name)

    def _id(self,session,kind):
        row=self.db.execute('SELECT n FROM am_ids WHERE session=? AND kind=?',(session,kind)).fetchone()
        n=(row[0] if row else 0)+1
        while any(self.db.execute(f'SELECT 1 FROM {table} WHERE session=? AND id=?',
                                 (session,f'{kind}_{n}')).fetchone()
                  for table in ['am_activities','am_places','am_interactions','am_entities']):
            n+=1
        self.db.execute('INSERT OR REPLACE INTO am_ids VALUES(?,?,?)',(session,kind,n));return f'{kind}_{n}'

    def observe_frames(self,session,frames,cutoff,capture_times=None,**ignored):
        cutoff=finite_time(cutoff)
        with self.atomic():
            for frame in frames:
                if frame.get('source_frame_id',frame['id'])!=frame['id']:continue
                at=finite_time(frame['video_time'])
                if at>cutoff:raise ValueError('Camera frame exceeds observation cutoff')
                raw,mime=decode_image(frame['image']);digest=hashlib.sha256(raw).hexdigest()
                old=self.db.execute('SELECT sha256,ts FROM frames WHERE session=? AND id=?',(session,frame['id'])).fetchone()
                if old and tuple(old)!=(digest,at):raise ValueError('Stored camera frame identity conflict')
                if not old:
                    target=self.directory/digest;asset=self.directory.parent/'trace/assets'/digest
                    if not target.exists():
                        if asset.exists():
                            try:os.link(asset,target)
                            except OSError:target.write_bytes(raw)
                        else:target.write_bytes(raw)
                    self.db.execute('INSERT INTO frames(session,id,ts,path,mime,sha256,vector,available_at) VALUES(?,?,?,?,?,?,NULL,?)',
                                    (session,frame['id'],at,str(target),mime,digest,cutoff))
                self.db.execute('INSERT OR IGNORE INTO am_frames(session,frame_id,ts,available_at,captured_at) VALUES(?,?,?,?,?)',
                    (session,frame['id'],at,cutoff,(capture_times or {}).get(frame['id']) if self.clock['enabled'] else None))

    def _current(self,session,cutoff):
        row=self.db.execute('SELECT activity_id FROM am_marks WHERE session=? AND available_at<=? ORDER BY ts DESC,seq DESC LIMIT 1',(session,cutoff)).fetchone()
        return row[0] if row else None

    def _active_interaction(self,session,cutoff):
        if not self.db.execute("SELECT 1 FROM sqlite_master WHERE name='am_interaction_state'").fetchone():return None
        row=self.db.execute('SELECT interaction_id FROM am_interaction_state WHERE session=? AND available_at<=? ORDER BY seq DESC LIMIT 1',(session,cutoff)).fetchone()
        return row[0] if row else None

    def _interaction(self,session,ident,cutoff):
        row=self.db.execute('SELECT i.*,r.from_frame,r.through_frame FROM am_interactions i JOIN am_interaction_refs r ON i.session=r.session AND i.id=r.interaction_id WHERE i.session=? AND i.id=? AND i.available_at<=?',(session,ident,cutoff)).fetchone()
        if row is None:return None
        value=dict(row)
        if self.db.execute("SELECT 1 FROM sqlite_master WHERE name='am_interaction_versions'").fetchone():
            latest=self.db.execute('SELECT * FROM am_interaction_versions WHERE session=? AND interaction_id=? AND available_at<=? ORDER BY seq DESC LIMIT 1',(session,ident,cutoff)).fetchone()
            if latest:value.update(text=latest['text'],batch_end=latest['end'],ts=latest['end'],through_frame=latest['through_frame'])
        return value

    def _extend_interaction(self,session,ident,frame,cutoff,text=None):
        old=self._interaction(session,ident,cutoff)
        if old is None:raise ValueError('Unknown interaction to extend')
        end=frame['video_time']
        if end<old['batch_end']:raise ValueError('An interaction update cannot reverse its already observed end')
        label=text.strip() if text is not None else old['text']
        if end!=old['batch_end'] or label!=old['text']:
            self.db.execute('INSERT INTO am_interaction_versions(session,interaction_id,text,end,through_frame,available_at) VALUES(?,?,?,?,?,?)',
                            (session,ident,label,end,frame['id'],cutoff))

    def _reference(self,session,fid,frames,cutoff):
        visible=next((f for f in frames if f['id']==fid and f.get('source_frame_id',fid)==fid),None)
        if visible:
            if visible['video_time']>cutoff:raise ValueError('Future evidence frame')
            return visible
        row=self.db.execute('SELECT ts FROM am_frames WHERE session=? AND frame_id=? AND ts<=? AND available_at<=?',(session,fid,cutoff,cutoff)).fetchone()
        if row is None:
            suffix=re.fullmatch(r'(.*?)(\d+)',fid)
            nearby=[]
            if suffix:
                for f in frames:
                    candidate=re.fullmatch(r'(.*?)(\d+)',f['id'])
                    if candidate and candidate[1]==suffix[1] and f.get('source_frame_id',f['id'])==f['id']:
                        nearby.append((abs(int(candidate[2])-int(suffix[2])),f['id'],f['video_time']))
            choices=', '.join(f'{ident} ({at:g}s)' for _,ident,at in sorted(nearby)[:3])
            raise ValueError(f'Frame {fid!r} is not an observed original at cutoff {cutoff:g}s. '
                +(f'Nearby observed IDs: {choices}. ' if choices else '')
                +'Use an actual displayed original Frame ID. Do not compute IDs by adding/subtracting.')
        return {'id':fid,'video_time':row['ts']}

    def _place(self,session,label,cutoff):
        if label is None:return None
        for row in self.db.execute('SELECT * FROM am_places WHERE session=? AND available_at<=?',(session,cutoff)):
            if key(row['label'])==key(label):return row['id']
        ident=self._id(session,'place');self.db.execute('INSERT INTO am_places VALUES(?,?,?,?)',(session,ident,label.strip(),cutoff));return ident

    def recording_state(self,session,cutoff,*,representatives_only=False):
        ident=self._current(session,cutoff)
        if not ident:return {'place':None,'activity':None}
        graph=self._snapshot(session,cutoff);a=graph['nodes'].get(ident)
        if not a:return {'place':None,'activity':None}
        place=graph['places'].get(a.get('place_id'))
        active=self._active_interaction(session,cutoff);interaction=graph['nodes'].get(active)
        result={'place':{'id':place['id'],'label':place['label']} if place else None,
                'activity':{'id':a['id'],'label':a['label'],'time_range':a['time_range'],
                            'interaction':{'id':interaction['id'],'text':interaction['label'],'from_frame':interaction['from_frame'],'through_frame':interaction['through_frame'],
                                           'representative_frame_ids':interaction['representative_frame_ids']} if interaction else None,
                            'interaction_count':len(a['children']),'entity_count':len(a['entity_ids'])}}
        if representatives_only:
            result['activity'].pop('interaction',None)
            if a['children']:
                last=graph['nodes'][a['children'][-1]]
                result['activity']['last_interaction']={'id':last['id'],'text':last['label'],
                    'representative_frame_ids':last.get('representative_frame_ids',[])}
        return result

    def activity_overview(self,session,cutoff):
        """All committed activity-level entries, chronological and without descendants."""
        graph=self._snapshot(session,cutoff)
        activities=sorted((n for n in graph['nodes'].values() if n['kind']=='activity'),
                          key=lambda n:(n['time_range'][0],n['id']))
        return [{'id':a['id'],'time_range':list(a['time_range']),
                 'place':graph['places'].get(a.get('place_id'),{}).get('label'),
                 'activity':a['label'],'time':self._activity_time(a)} for a in activities]

    def validate_call(self,kind,session,args,frames,cutoff,known_ids=None,*,record_schema=None):
        if kind=='memory_record':
            from .activity_schema import RECORD
            from .protocol_errors import schema_issues,describe_issues
            issues=schema_issues(RECORD if record_schema is None else record_schema,args)
            if issues:raise ValueError(describe_issues(issues))
            for item in args.get('interactions',[]):
                interval='from_frame' in item and 'through_frame' in item
                if interval:
                    first,last=[self._reference(session,item[name],frames,cutoff) for name in ['from_frame','through_frame']]
                    if first['video_time']>last['video_time']:raise ValueError('Interaction frame interval is reversed')
                for fid in item.get('representative_frame_ids',[]):
                    ref=self._reference(session,fid,frames,cutoff)
                    if interval and not first['video_time']<=ref['video_time']<=last['video_time']:
                        raise ValueError('A representative frame must lie inside its interaction interval')
            for item in args.get('entities',[]):
                self._reference(session,item['frame_id'],frames,cutoff)
            return
        if kind=='keyframe_write':raise ValueError('Model-selected memory images are globally disabled; camera originals are archived automatically')
        if kind in {'memory_retrieve','memory_browse'}:
            from .activity_schema import arguments
            from .protocol_errors import schema_issues,describe_issues
            issues=schema_issues(arguments({'type':'string','minLength':1})[kind],args)
            if issues:raise ValueError(describe_issues(issues))
            if args.get('time'):self._resolve_time(session,args['time'],cutoff)
            graph=self._snapshot(session,cutoff)
            for name in ['node_id','entity_id']:
                if args.get(name):
                    ident=args[name]
                    if known_ids is not None and ident not in known_ids:raise ValueError('Use a returned memory ID')
                    if ident not in graph['nodes'] and ident not in graph['entities'] and ident not in graph['places']:raise ValueError('Unknown or future memory ID')
            return
        if kind in {'memory_inspect','memory_expand'}:
            from .activity_schema import arguments
            from .protocol_errors import schema_issues,describe_issues
            issues=schema_issues(arguments({'type':'string','minLength':1})[kind],args)
            if issues:raise ValueError(describe_issues(issues))
            if 'activity_id' in args:self._activity_record(session,args['activity_id'],cutoff,known_ids)
            elif 'interaction_id' in args:self._interaction_evidence(session,args['interaction_id'],cutoff,known_ids)
            else:
                _,refs=self._entity_evidence(session,args['entity_id'],cutoff,known_ids)
                if args.get('frame_id') and args['frame_id'] not in {r['frame_id'] for r in refs}:
                    raise ValueError('frame_id must be a recorded reference of this entity')
            if args.get('time'):self._resolve_time(session,args['time'],cutoff)
            return
        raise ValueError('Unsupported activity memory operation')

    def commit_turn(self,session,records,frames,new_frames,cutoff,capture_times=None,known_ids=None,*,segment_start=None,segment_end=None,record_schema=None,**ignored):
        if len(records)>1:raise ValueError('Return at most one current activity patch per round')
        cutoff=finite_time(cutoff);start=min((f['video_time'] for f in new_frames),default=cutoff)
        with self.atomic():
            self.observe_frames(session,new_frames,cutoff,capture_times)
            self.db.executemany('UPDATE am_frames SET reviewed_at=coalesce(reviewed_at,?) WHERE session=? AND frame_id=?',
                                [(cutoff,session,f['id']) for f in new_frames])
            if not records:
                if new_frames and not self._current(session,cutoff):raise ValueError('Initialize place and activity on the first observed batch')
                active=self._active_interaction(session,cutoff)
                if active and new_frames:self._extend_interaction(session,active,max(new_frames,key=lambda f:f['video_time']),cutoff)
                self._refresh_times(session,cutoff)
                return []
            args,operation_id=records[0];self.validate_call('memory_record',session,args,frames,cutoff,known_ids,record_schema=record_schema)
            visible={f['id']:f for f in frames}
            references=[x[k] for x in args.get('interactions',[]) for k in ['from_frame','through_frame']]+[x['frame_id'] for x in args.get('entities',[])]+[fid for x in args.get('interactions',[]) for fid in x.get('representative_frame_ids',[])]
            visible.update({fid:self._reference(session,fid,frames,cutoff) for fid in references})
            fingerprint=hashlib.sha256(packed([args,cutoff,start,[f['id'] for f in new_frames]]).encode()).hexdigest()
            old=self.db.execute('SELECT * FROM am_receipts WHERE session=? AND operation_id=?',(session,operation_id)).fetchone()
            if old:
                if old['fingerprint']!=fingerprint:raise ValueError('Memory operation identity reused for different content')
                return [json.loads(old['result'])]
            ident=self._current(session,cutoff);graph=self._snapshot(session,cutoff);current=graph['nodes'].get(ident)
            if current is None and ('activity' not in args or 'place' not in args):raise ValueError('Initialize activity and place; use place:null only if the location is unknown')
            label=args.get('activity',current['label'] if current else None)
            if not label or key(label) in {'unknown','unchanged','same','unclassified','同上','未知'}:raise ValueError('Describe the actual meaningful current activity')
            place=self._place(session,args['place'],cutoff) if 'place' in args else current.get('place_id')
            changed=current is None or place!=current.get('place_id') or key(label)!=key(current['label']) and not args.get('refine_activity')
            if args.get('refine_activity') and (current is None or place!=current.get('place_id')):raise ValueError('Refinement keeps an existing activity in the same place')
            active=self._active_interaction(session,cutoff)
            if changed:
                ident=self._id(session,'activity');boundary=segment_start if segment_start is not None else start if current is None else max(start,min((visible[f]['video_time'] for f in references),default=cutoff))
                self.db.execute('INSERT INTO am_activities VALUES(?,?,?,?,?,?)',(session,ident,place,label.strip(),boundary,cutoff))
                self.db.execute('INSERT INTO am_marks(session,ts,activity_id,available_at,batch_start,batch_end) VALUES(?,?,?,?,?,?)',(session,boundary,ident,cutoff,start,cutoff))
            elif args.get('refine_activity') and label!=current['label']:
                self.db.execute('INSERT INTO am_labels(session,activity_id,label,available_at) VALUES(?,?,?,?)',(session,ident,label.strip(),cutoff))
            # Silence means the active interaction CONTINUES, rather than adding
            # a fresh one-frame event. A new interaction/place/activity closes it.
            if active and new_frames:
                edge=boundary if changed else min((visible[x['from_frame']]['video_time'] for x in args.get('interactions',[])),default=start) if 'interactions' in args else cutoff+1
                continuing=[f for f in new_frames if f['video_time']<edge]
                if continuing:self._extend_interaction(session,active,max(continuing,key=lambda f:f['video_time']),cutoff)
            interactions=[]
            last_interaction=None
            ordered=sorted(args.get('interactions',[]),key=lambda x:(visible[x['from_frame']]['video_time'],visible[x['through_frame']]['video_time']))
            for interaction in ordered:
                text=interaction['text']
                first,last=interaction['from_frame'],interaction['through_frame'];left,right=visible[first]['video_time'],visible[last]['video_time']
                activity_start=self.db.execute('SELECT start FROM am_activities WHERE session=? AND id=?',(session,ident)).fetchone()[0]
                if left < activity_start:
                    first_owned=min((f for f in new_frames if f['video_time']>=activity_start),key=lambda f:f['video_time'],default=None)
                    raise ValueError(f'Interaction {first!r}..{last!r} starts at {left:g}s, before this activity starts at {activity_start:g}s'
                        +(f' (first owned frame {first_owned["id"]!r})' if first_owned else '')
                        +'. The previous segment ends inclusively; this segment starts at the NEXT observed frame. Move the interaction to the correct segment or use a start frame within this activity. Keep still-valid representative choices.')
                matches=[self._interaction(session,r[0],cutoff) for r in self.db.execute('SELECT i.id FROM am_interactions i JOIN am_interaction_refs r ON i.session=r.session AND i.id=r.interaction_id WHERE i.session=? AND i.activity_id=? AND r.from_frame=?',(session,ident,first))]
                existing=next((r for r in matches if r['id']==active or key(r['text'])==key(text)),None)
                if existing:
                    iid=existing['id'];self._extend_interaction(session,iid,visible[last],cutoff,text)
                else:
                    iid=self._id(session,'interaction')
                    self.db.execute('INSERT INTO am_interactions VALUES(?,?,?,?,?,?,?,?)',(session,iid,ident,text.strip(),right,cutoff,left,right))
                    self.db.execute('INSERT INTO am_interaction_refs VALUES(?,?,?,?)',(session,iid,first,last))
                if 'representative_frame_ids' in interaction:
                    self._set_representatives(session,iid,interaction['representative_frame_ids'],cutoff)
                interactions.append(iid);last_interaction=(iid,right,interaction.get('ongoing',True))
            next_active=None if changed else active
            if 'interactions' in args:
                observed_end=max((f['video_time'] for f in new_frames),default=cutoff)
                next_active=last_interaction[0] if last_interaction and last_interaction[1]==observed_end and last_interaction[2] else None
            entities=[]
            for item in args.get('entities',[]):
                name=item['name'];fid=item['frame_id'];at=visible[fid]['video_time']
                entity=next((r for r in self.db.execute('SELECT * FROM am_entities WHERE session=? AND available_at<=?',(session,cutoff)) if key(r['label'])==key(name)),None)
                eid=entity['id'] if entity else self._id(session,'entity')
                if not entity:self.db.execute('INSERT INTO am_entities VALUES(?,?,?,?)',(session,eid,name.strip(),cutoff))
                self.db.execute('INSERT OR IGNORE INTO am_mentions VALUES(?,?,?,?,?)',(session,ident,eid,at,cutoff))
                self.db.execute('INSERT OR IGNORE INTO am_entity_frames VALUES(?,?,?,?,?,?)',(session,ident,eid,fid,at,cutoff));entities.append(eid)
            if args.get('end_activity'):
                self.db.execute('INSERT INTO am_marks(session,ts,activity_id,available_at,batch_start,batch_end) VALUES(?,?,?,?,?,?)',(session,(segment_end if segment_end is not None else cutoff)+1e-6,None,cutoff,start,cutoff))
                next_active=None
            if next_active!=active:
                self.db.execute('INSERT INTO am_interaction_state(session,interaction_id,available_at) VALUES(?,?,?)',(session,next_active,cutoff))
            result={'recorded':True,'activity_id':ident,'interaction_ids':interactions,'entity_ids':entities,
                    'time':cutoff,'review_range':[start,segment_end if segment_end is not None else cutoff],'time_owner':'harness','boundary_resolution':'window_segment_partition' if segment_start is not None else 'cited_frames_or_observation_cutoff',
                    'model_image_writes':False,'automatic_frames':len(new_frames),'index':{'status':'pending'},'storage_committed':True}
            self.db.execute('INSERT INTO am_receipts VALUES(?,?,?,?)',(session,operation_id,fingerprint,packed(result)))
            self._refresh_times(session,cutoff)
            return [result]

    def window_segments(self,session,records,frames,reviewed,cutoff):
        """Validate a partition; frame references, not model clocks, define its bounds."""
        from .window_memory import LEGACY_RECORD_SCHEMA as RECORD_SCHEMA
        from .window_memory import normalize_records
        from .protocol_errors import schema_issues,describe_issues
        records,_=normalize_records(records)
        ordered=sorted(reviewed,key=lambda f:(f['video_time'],f['id']))
        if not ordered:raise ValueError('A window update requires unreviewed camera frames')
        positions={f['id']:i for i,f in enumerate(ordered)};left=0;segments=[]
        for index,raw in enumerate(records or [{}]):
            if raw:
                issues=schema_issues(RECORD_SCHEMA,raw)
                if issues:raise ValueError(describe_issues(issues))
            final=index==len(records or [{}])-1
            endpoint=ordered[-1]['id'] if final else raw.get('through_frame')
            if endpoint not in positions:raise ValueError(f'memory[{index}].through_frame must end this segment at a reviewed original; every non-final segment needs it')
            right=positions[endpoint]
            if right<left or final and right!=len(ordered)-1:raise ValueError('Memory segments must advance and cover the whole requested window')
            patch={k:copy.deepcopy(v) for k,v in raw.items() if k!='through_frame'}
            if patch:self.validate_call('memory_record',session,patch,frames,cutoff,record_schema=RECORD_SCHEMA)
            segment=ordered[left:right+1];lo,hi=segment[0]['video_time'],segment[-1]['video_time']
            for item in patch.get('interactions',[]):
                for fid in item['representative_frame_ids']:
                    if self._reference(session,fid,frames,cutoff)['video_time']>hi:
                        raise ValueError(f'memory[{index}] representative frame cannot be later than its activity segment')
            for item in patch.get('entities',[]):
                at=self._reference(session,item['frame_id'],frames,cutoff)['video_time']
                if at>hi:raise ValueError(f'memory[{index}] entity frame cannot be later than its activity segment')
            segments.append((patch,segment));left=right+1
        return segments

    def commit_window(self,session,records,frames,reviewed,cutoff,operation_id,capture_times=None):
        from .window_memory import RECORD_SCHEMA
        from .window_memory import normalize_records
        records,_=normalize_records(records)
        fingerprint=hashlib.sha256(packed([records,[f['id'] for f in reviewed],cutoff]).encode()).hexdigest()
        with self.atomic():
            old=self.db.execute('SELECT * FROM am_receipts WHERE session=? AND operation_id=?',(session,operation_id)).fetchone()
            if old:
                if old['fingerprint']!=fingerprint:raise ValueError('Window operation identity reused for different content')
                return json.loads(old['result'])
            segments=self.window_segments(session,records,frames,reviewed,cutoff);results=[]
            for i,(patch,segment) in enumerate(segments):
                op=hashlib.sha256(f'{operation_id}:{i}'.encode()).hexdigest()[:32]
                results.extend(self._commit_keyframe_segment(session,patch,frames,segment,cutoff,op,capture_times))
            result={'window_id':operation_id,'records':results,'reviewed_frame_ids':[f['id'] for f in reviewed],
                    'storage_committed':True,'index':{'status':'pending'},'time':cutoff}
            self.db.execute('INSERT INTO am_receipts VALUES(?,?,?,?)',(session,operation_id,fingerprint,packed(result)))
            return result

    def _snapshot(self,session,cutoff,filters=None,*,vectors=False,exclude_frame_ids=(),exclude_observation_ids=()):
        args=filters or {};window=args.get('time_range',{});lo=window.get('start',0);hi=min(cutoff,window.get('end',cutoff))
        marks=[dict(r) for r in self.db.execute('SELECT * FROM am_marks WHERE session=? AND available_at<=? ORDER BY ts,seq',(session,cutoff))]
        def owner(t):
            ident=None
            for m in marks:
                if m['ts']>t:break
                ident=m['activity_id']
            return ident
        reviewed=' AND reviewed_at<=?' if 'reviewed_at' in {r[1] for r in self.db.execute('PRAGMA table_info(am_frames)')} else ''
        frame_rows=[dict(r) for r in self.db.execute('SELECT * FROM am_frames WHERE session=? AND ts<=? AND available_at<=?'+reviewed+' ORDER BY ts,frame_id',(session,cutoff,cutoff,*([cutoff] if reviewed else []))) if lo<=r['ts']<=hi and r['frame_id'] not in exclude_frame_ids]
        defs={r['id']:dict(r) for r in self.db.execute('SELECT * FROM am_activities WHERE session=? AND available_at<=?',(session,cutoff))}
        for row in self.db.execute('SELECT * FROM am_labels WHERE session=? AND available_at<=? ORDER BY seq',(session,cutoff)):
            if row['activity_id'] in defs:defs[row['activity_id']]['label']=row['label']
        if self.db.execute("SELECT 1 FROM sqlite_master WHERE name='am_place_versions'").fetchone():
            for row in self.db.execute('SELECT * FROM am_place_versions WHERE session=? AND available_at<=? ORDER BY seq',(session,cutoff)):
                if row['activity_id'] in defs:defs[row['activity_id']]['place_id']=row['place_id']
        active=self._current(session,cutoff);active_interaction=self._active_interaction(session,cutoff);nodes={}
        def activity(ident):
            if not ident or ident not in defs:return None
            if ident not in nodes:
                d=defs[ident];nodes[ident]={'id':ident,'kind':'activity','label':d['label'],'place_id':d['place_id'],'children':[],
                    'entity_ids':[],'frame_ids':[],'time_range':None,'closed':ident!=active,'notes':[]}
            return nodes[ident]
        def extend(node,times):
            old=node['time_range'];node['time_range']=[min(times[0],old[0]),max(times[1],old[1])] if old else list(times)
        for f in frame_rows:
            a=activity(owner(f['ts']))
            if a is not None:a['frame_ids'].append(f['frame_id']);extend(a,[f['ts'],f['ts']])
        for base in self.db.execute('SELECT * FROM am_interactions WHERE session=? AND ts<=? AND available_at<=? ORDER BY ts,id',(session,cutoff,cutoff)):
            row=self._interaction(session,base['id'],cutoff)
            if row['id'] in exclude_observation_ids or not lo<=row['ts']<=hi:continue
            a=activity(row['activity_id'])
            if a is None:continue
            evidence_only=row['from_frame'] is None and row['through_frame'] is None
            reps=self._representatives(session,row['id'],cutoff)
            ids=[f['frame_id'] for f in frame_rows if (f['frame_id'] in reps if evidence_only else row['batch_start']<=f['ts']<=row['batch_end']) and owner(f['ts'])==a['id']]
            times=[f['ts'] for f in frame_rows if f['frame_id'] in ids]
            span=[min(times),max(times)] if times else [row['ts'],row['ts']]
            n={'id':row['id'],'kind':'interaction','parent':a['id'],'label':row['text'],'notes':[row['text']],
               'time_range':span if evidence_only else [row['batch_start'],row['batch_end']],'review_range':[row['batch_start'],row['batch_end']],
               'frame_ids':ids,'children':[],'closed':True if evidence_only else row['id']!=active_interaction or a['closed'],
               'evidence_type':'representative_frames' if evidence_only else 'text','time_owner':'harness'}
            nodes[n['id']]=n;a['children'].append(n['id']);extend(a,n['time_range'])
            if not evidence_only:n['from_frame'],n['through_frame']=row['from_frame'],row['through_frame']
            n['representative_frame_ids']=reps
        nodes={i:n for i,n in nodes.items() if n['time_range'] is not None}
        entities={}
        for row in self.db.execute('SELECT e.*,m.activity_id,m.ts FROM am_entities e JOIN am_mentions m ON e.session=m.session AND e.id=m.entity_id WHERE e.session=? AND e.available_at<=? AND m.available_at<=?',(session,cutoff,cutoff)):
            if row['activity_id'] not in nodes or not lo<=row['ts']<=hi:continue
            eid=row['id'];a=nodes[row['activity_id']]
            e=entities.setdefault(eid,{'id':eid,'kind':'entity','label':row['label'],'occurrences':[], 'children':[],'frame_ids':[],'time_range':None,'_activity_frames':{}})
            if a['id'] not in e['occurrences']:e['occurrences'].append(a['id']);a['entity_ids'].append(eid)
            extend(e,[row['ts'],row['ts']])
        visible_frame_ids={f['frame_id'] for f in frame_rows}
        for r in self.db.execute('SELECT * FROM am_entity_frames WHERE session=? AND available_at<=?',(session,cutoff)):
            if r['entity_id'] in entities and r['activity_id'] in nodes and r['frame_id'] in visible_frame_ids:
                e=entities[r['entity_id']]
                if r['frame_id'] not in e['frame_ids']:e['frame_ids'].append(r['frame_id'])
                e['_activity_frames'].setdefault(r['activity_id'],[]).append(r['frame_id'])
                extend(e,[r['ts'],r['ts']])
        places={}
        for row in self.db.execute('SELECT * FROM am_places WHERE session=? AND available_at<=?',(session,cutoff)):
            visits=[a for a in nodes.values() if a['kind']=='activity' and a['place_id']==row['id']]
            if visits:places[row['id']]={'id':row['id'],'kind':'place','label':row['label'],'children':[a['id'] for a in visits],
                'time_range':[min(a['time_range'][0] for a in visits),max(a['time_range'][1] for a in visits)],'frame_ids':[]}
        for n in nodes.values():
            if n['kind']=='activity':n['_document']='\n'.join([n['label'],places.get(n['place_id'],{}).get('label',''),*[nodes[i]['label'] for i in n['children']],*[entities[i]['label'] for i in n['entity_ids']]])
            else:n['_document']=n['label']
        for n in [*entities.values(),*places.values()]:n['_document']=n['label']
        graph={'nodes':nodes,'entities':entities,'places':places,'active_path':[active] if active in nodes else [],'cutoff':cutoff}
        graph['_frame_times']={f['frame_id']:f['ts'] for f in frame_rows}
        captured={f['frame_id']:f['captured_at'] for f in frame_rows if f['captured_at'] is not None}
        for n in nodes.values():
            times=[captured[f] for f in n['frame_ids'] if f in captured]
            if times:n['absolute_time_range']=[min(times),max(times)]
        if vectors:
            cache={r['key']:json.loads(r['vector']) for r in self.db.execute('SELECT * FROM am_vectors')}
            for n in [*nodes.values(),*entities.values(),*places.values()]:
                field=n['kind'];n['_text']=cache.get(self._cache_key(field+'\n'+n['label']));n['_visual']=None
                if field=='activity':
                    n['_field_vectors']={f:[cache.get(self._cache_key(f+'\n'+text)) for text in values]
                                         for f,values in self._field_texts(graph,n).items()}
        return graph

    def _resolve_time(self,session,spec,observed):
        now=self.db.execute('SELECT ts,captured_at FROM am_frames WHERE session=? AND ts<=? AND available_at<=? AND captured_at IS NOT NULL ORDER BY ts DESC LIMIT 1',(session,observed,observed)).fetchone()
        return memory_time_window(spec,now_video=observed,now_absolute=now['captured_at']+observed-now['ts'] if now else None)

    def _refresh_times(self,session,cutoff):
        """Version intervals so a future transition cannot alter an archived prefix."""
        g=self._snapshot(session,cutoff)
        for a in g['nodes'].values():
            if a['kind']!='activity':continue
            start,end=a['time_range'];left,right=a.get('absolute_time_range',[None,None])
            old=self.db.execute('SELECT start,end,absolute_start,absolute_end FROM am_time_index WHERE session=? AND activity_id=? ORDER BY seq DESC LIMIT 1',(session,a['id'])).fetchone()
            if old is None or tuple(old)!=(start,end,left,right):
                self.db.execute('INSERT INTO am_time_index(session,activity_id,start,end,absolute_start,absolute_end,available_at) VALUES(?,?,?,?,?,?,?)',(session,a['id'],start,end,left,right,cutoff))

    def _time_ids(self,session,resolved,archive_cutoff):
        prefix='absolute_' if resolved['basis']=='absolute' else ''
        # Only the last version visible at the archived cutoff participates.
        rows=self.db.execute(f'''SELECT t.activity_id FROM am_time_index t
            WHERE t.session=? AND t.available_at<=? AND t.{prefix}end>=? AND t.{prefix}start<=?
            AND t.seq=(SELECT max(v.seq) FROM am_time_index v
                       WHERE v.session=t.session AND v.activity_id=t.activity_id AND v.available_at<=?)''',
            (session,archive_cutoff,resolved['start'],resolved['end'],archive_cutoff))
        return {r[0] for r in rows}

    def _cache_key(self,text):return hashlib.sha256(packed([self.embedding['model'] if self.embedding else None,text]).encode()).hexdigest()

    async def finish_index(self,session,cutoff,operation_id):
        receipt=self.db.execute('SELECT result FROM am_receipts WHERE session=? AND operation_id=?',(session,operation_id)).fetchone()
        if not receipt:raise ValueError('Unknown activity memory commit')
        result=json.loads(receipt[0]);result['index']=await self.index_pending(session,cutoff);return result

    async def index_pending(self,session,cutoff,*,activity_ids=None,selected_fields=None):
        if self.http is None:return {'status':'disabled','visual_source':'disabled','text_only':True}
        graph=self._snapshot(session,cutoff);calls=0
        try:
            fields={}
            for node in graph['nodes'].values():
                if node['kind']=='activity' and (activity_ids is None or node['id'] in activity_ids):
                    for field,values in self._field_texts(graph,node).items():
                        if selected_fields is not None and field not in selected_fields:continue
                        for text in values:fields[self._cache_key(field+'\n'+text)]=text
            for cache_key,text in fields.items():
                if self.db.execute('SELECT 1 FROM am_vectors WHERE key=?',(cache_key,)).fetchone():continue
                vec=await self._embed([{'type':'text','text':text}])
                with self.atomic():
                    self.db.execute('INSERT OR IGNORE INTO am_vectors VALUES(?,?)',(cache_key,packed(vec)))
                    self.db.execute("INSERT OR IGNORE INTO ego_meta VALUES('embedding_signature',?)",(packed([self.embedding['model'],len(vec)]),))
                calls+=1
            return {'status':'ready','embedding_calls':calls,'text_only':True,'fields':['place','activity','interaction','entity'],'visual_source':'disabled'}
        except Exception as exc:return {'status':'pending','error':type(exc).__name__+': '+str(exc),'storage_committed':True,'text_only':True}

    @staticmethod
    def _public(node):
        if node.get('evidence_type')=='representative_frames':
            return {k:copy.deepcopy(node[k]) for k in ['id','kind','label','parent','representative_frame_ids','evidence_type'] if k in node}
        return {k:copy.deepcopy(v) for k,v in node.items() if not k.startswith('_')}

    def _context(self,graph,node):
        if node['kind']=='activity':
            return {'kind':'activity',**self._entry(graph,node),'child_count':len(node['children']),
                    'children':list(node['children']),'entity_ids':list(node['entity_ids'])}
        result=self._public(node);result['child_count']=len(node.get('children',[]))
        if node['kind']=='interaction':
            result.pop('frame_ids',None);result['frame_count']=len(node['frame_ids'])
        if node.get('parent'):result['entry_id']=node['parent']
        return result

    def catalog(self,session,cutoff):
        g=self._snapshot(session,cutoff);activities=[n for n in g['nodes'].values() if n['kind']=='activity']
        return {'activities':[{k:n[k] for k in ['id','label','place_id','time_range','closed']} for n in activities[-32:]],
                'entities':[self._public(n) for n in list(g['entities'].values())[-32:]],
                'places':[self._public(n) for n in list(g['places'].values())[-32:]],
                'activity_count':len(activities),'entity_count':len(g['entities']),'place_count':len(g['places']),
                'truncated':max(len(activities),len(g['entities']),len(g['places']))>32}

    def _scope(self,observed,archive):
        cutoff=observed if archive is ALL_HISTORY else min(observed,archive) if archive is not None else None
        return cutoff,{'visibility':'committed_windows' if archive is ALL_HISTORY else 'archived_context_only','archive_cutoff':cutoff,'observation_cutoff':observed,
                       'time_owner':'harness','model_image_writes':False}

    async def browse(self,session,arguments,cutoff,*,known_ids=None,archive_cutoff=ALL_HISTORY,exclude_frame_ids=(),exclude_observation_ids=()):
        self.validate_call('memory_browse',session,arguments,[],cutoff,known_ids)
        resolved=self._resolve_time(session,arguments['time'],cutoff) if arguments.get('time') else None
        cutoff,visibility=self._scope(cutoff,archive_cutoff)
        if cutoff is None:return {'nodes':[],'total':0,**visibility}
        g=self._snapshot(session,cutoff)
        all_nodes={**g['nodes'],**g['entities'],**g['places']};root=all_nodes.get(arguments.get('node_id'))
        values=[all_nodes[i] for i in root.get('occurrences',root.get('children',[])) if i in all_nodes] if root else [n for n in all_nodes.values() if n['kind']==arguments.get('level','activity')]
        if resolved:
            allowed=self._time_ids(session,resolved,cutoff)
            values=[n for n in values if n['id'] in allowed or n.get('parent') in allowed or allowed.intersection(n.get('occurrences',n.get('children',[])))]
        values.sort(key=lambda n:(n['time_range'][0],n['id']));offset=arguments.get('offset',0);limit=arguments.get('limit',16)
        result={'nodes':[self._context(g,n) for n in values[offset:offset+limit]],'total':len(values),
                'offset':offset,'next_offset':offset+limit if offset+limit<len(values) else None,'cutoff':cutoff,**visibility}
        if root:result['node']=self._context(g,root)
        return result

    def _activity_time(self, activity):
        start, end = activity['time_range']
        bounds = {'video': {'start': start, 'end': end}}
        if activity.get('absolute_time_range'):
            start, end = activity['absolute_time_range']
            bounds['absolute'] = {'start': iso(start, self.clock['zone']),
                                  'end': iso(end, self.clock['zone'])}
            bounds['source'] = self.clock['source']
        return bounds

    def _entry(self,graph,activity,*,matches=None):
        a=activity;place=graph['places'].get(a.get('place_id'))
        interactions=[]
        for ident in a['children']:
            if matches is not None and ident not in matches.get('interaction',()):continue
            n=graph['nodes'][ident]
            if n.get('evidence_type')=='representative_frames':
                interactions.append({'id':n['id'],'text':n['label'],
                    'representative_frame_ids':n['representative_frame_ids'],'frame_count':len(n['frame_ids'])})
                continue
            interactions.append({'id':n['id'],'text':n['label'],'time_range':n['time_range'],
                                 'from_frame':n.get('from_frame'),'through_frame':n.get('through_frame'),
                                 'representative_frame_ids':n.get('representative_frame_ids',[]),
                                 'frame_count':len(n['frame_ids']),'ongoing':not n['closed']})
        entities=[{'id':e['id'],'name':e['label'],'frame_ids':e.get('_activity_frames',{}).get(a['id'],[f for f in e['frame_ids'] if f in a['frame_ids']])}
                  for e in (graph['entities'][i] for i in a['entity_ids'])
                  if matches is None or e['id'] in matches.get('entity',())]
        return {'id':a['id'],'place':place['label'] if place else None,
                'activity':a['label'],'time':self._activity_time(a),
                **({'interactions':interactions} if matches is None or 'interaction' in matches else {}),
                **({'entities':entities} if matches is None or 'entity' in matches else {}),
                'frame_count':len(a['frame_ids']),'closed':a['closed'],'time_owner':'harness'}

    @staticmethod
    def _field_texts(graph,a):
        return {'place':[graph['places'][a['place_id']]['label']] if a.get('place_id') else [],
                'activity':[a['label']] if a['label'] else [],
                'interaction':[graph['nodes'][i]['label'] for i in a['children']],
                'entity':[graph['entities'][i]['label'] for i in a['entity_ids']]}

    async def search(self,session_id,*,cutoff,arguments,frames=(),known_ids=None,image_budget=None,archive_cutoff=ALL_HISTORY,exclude_frame_ids=(),exclude_observation_ids=()):
        session=session_id;args=arguments;self.validate_call('memory_retrieve',session,args,frames,cutoff,known_ids)
        resolved=self._resolve_time(session,args['time'],cutoff) if args.get('time') else None
        cutoff,visibility=self._scope(cutoff,archive_cutoff)
        if cutoff is None:return {'entries':[],'frames':[],'coverage':'no_archived_history',**visibility}
        # Time and archive scope apply before scoring. Child queries return
        # selected matches with their activity, rather than all their siblings.
        g=self._snapshot(session,cutoff)
        candidates=[n for n in g['nodes'].values() if n['kind']=='activity']
        if resolved:
            allowed=self._time_ids(session,resolved,cutoff)
            candidates=[n for n in candidates if n['id'] in allowed]
        fields=[f for f in ['place','activity','interaction','entity'] if f in args]
        if fields and self.http and candidates:
            await self.index_pending(session,cutoff,activity_ids={n['id'] for n in candidates},selected_fields=set(fields))
        cache={r['key']:json.loads(r['vector']) for r in self.db.execute('SELECT * FROM am_vectors')}
        query_vectors={}
        if self.http and candidates:
            for text in dict.fromkeys(args[f] for f in fields):
                query_vectors[text]=await self._embed([{'type':'text','text':text}],query=True)
        order=args.get('order','relevance');limit=args.get('limit',8)
        child_fields=set(fields)&{'interaction','entity'}
        ranked=[];hits=[]
        for a in candidates:
            field_texts=self._field_texts(g,a);scores={};children={}
            for field in fields:
                values=field_texts[field];qvec=query_vectors.get(args[field]);words=terms(args[field])
                if qvec:
                    similarities=[max(0.,cosine(qvec,cache.get(self._cache_key(field+'\n'+text)))) for text in values]
                elif words:
                    similarities=[len(words & terms(text))/len(words) for text in values]
                else:similarities=[0.]*len(values)
                scores[field]=max(similarities,default=0.)
                if field in child_fields:
                    children[field]=list(zip(a['children'] if field=='interaction' else a['entity_ids'],similarities))
            if child_fields:
                for field,items in children.items():
                    for ident,similarity in items:
                        # A place/activity match alone must not manufacture a
                        # matching child when its own field did not match.
                        if similarity<=0:continue
                        hits.append({'activity':a,'field':field,'id':ident,'similarity':similarity,
                                     'field_scores':scores,'score':sum({**scores,field:similarity}.values())})
                continue
            score=sum(scores.values())
            if fields and score<=0:continue
            ranked.append({**self._entry(g,a),'field_scores':scores,'score':score})
        if child_fields:
            # Limit actual child hits before grouping; a busy activity cannot
            # expose all its other children merely because one child matched.
            hits.sort(key=(lambda hit:hit['activity']['time_range'][0]) if order=='earliest' else
                          (lambda hit:-hit['activity']['time_range'][1]) if order=='latest' else
                          (lambda hit:(-hit['score'],hit['activity']['time_range'][0])))
            grouped={}
            for hit in hits[:limit]:
                ident=hit['activity']['id']
                group=grouped.setdefault(ident,{'activity':hit['activity'],'matches':{},
                    'field_scores':{f:0. if f in child_fields else value for f,value in hit['field_scores'].items()}})
                field=hit['field']
                group['matches'].setdefault(field,set()).add(hit['id'])
                group['field_scores'][field]=max(group['field_scores'][field],hit['similarity'])
            for group in grouped.values():
                ranked.append({**self._entry(g,group['activity'],matches=group['matches']),
                    'field_scores':group['field_scores'],'score':sum(group['field_scores'].values())})
            total_matches=len({hit['activity']['id'] for hit in hits})
            truncated=len(hits)>limit
        else:
            total_matches=len(ranked);truncated=len(ranked)>limit
        ranked.sort(key=(lambda e:e['time']['video']['start']) if order=='earliest' else (lambda e:-e['time']['video']['end']) if order=='latest' else (lambda e:(-e['score'],e['time']['video']['start'])))
        return {'entries':ranked[:limit],'fields':fields,'score_rule':'sum_of_field_scores',
                'array_field_rule':'maximum_item_similarity','images_attached':False,
                'total_matches':total_matches,'truncated':truncated,
                **({'resolved_time':resolved} if resolved else {}),
                'visual_index_source':'disabled','cutoff':cutoff,**visibility}

    async def inspect(self,session_id,arguments,cutoff,*,frames=(),known_ids=None,image_budget=None,
                      archive_cutoff=ALL_HISTORY,exclude_frame_ids=(),exclude_observation_ids=(),**ignored):
        return await ActivityEvidence.inspect(self,session_id,arguments,cutoff,frames=frames,
            known_ids=known_ids,image_budget=image_budget,archive_cutoff=archive_cutoff,
            exclude_frame_ids=exclude_frame_ids,exclude_observation_ids=exclude_observation_ids)

    async def expand(self,session_id,arguments,cutoff,*,frames=(),known_ids=None,image_budget=None,
                     archive_cutoff=ALL_HISTORY,exclude_frame_ids=(),exclude_observation_ids=(),**ignored):
        return await ActivityEvidence.expand(self,session_id,arguments,cutoff,frames=frames,
            known_ids=known_ids,image_budget=image_budget,archive_cutoff=archive_cutoff,
            exclude_frame_ids=exclude_frame_ids,exclude_observation_ids=exclude_observation_ids)
