"""Transactional, immutable author-project revisions and generation lineage.

Only metadata/JSON lives in SQLite; managed media remains in AssetStore. Every
operation uses its own connection so HTTP threads never share SQLite handles.
"""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sqlite3
import time
import uuid

from .validation import finite_json, normalize_document, validate_id


class RevisionConflict(ValueError):
    def __init__(self, current_revision):
        self.current_revision = current_revision
        super().__init__('The project changed; reload its current revision before saving')


def _dump(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',', ':'),allow_nan=False)


class WorldStore:
    def __init__(self, data_dir):
        self.folder = Path(data_dir) / 'world'
        self.folder.mkdir(parents=True,exist_ok=True)
        self.path = self.folder / 'world.sqlite3'
        with self._connection() as connection:
            version = connection.execute('PRAGMA user_version').fetchone()[0]
            if version not in (0,1): raise ValueError('Unsupported World Store schema version')
            connection.execute('PRAGMA journal_mode=WAL')
            connection.executescript('''
                CREATE TABLE IF NOT EXISTS projects (
                    id TEXT PRIMARY KEY, head_revision TEXT, title TEXT NOT NULL,
                    created REAL NOT NULL, updated REAL NOT NULL,
                    FOREIGN KEY(head_revision) REFERENCES revisions(id)
                );
                CREATE TABLE IF NOT EXISTS revisions (
                    id TEXT PRIMARY KEY, project_id TEXT NOT NULL, parent_id TEXT,
                    sequence INTEGER NOT NULL CHECK(sequence>0), created REAL NOT NULL,
                    title TEXT NOT NULL, document TEXT NOT NULL, sha256 TEXT NOT NULL,
                    UNIQUE(project_id,sequence), UNIQUE(project_id,id),
                    FOREIGN KEY(project_id) REFERENCES projects(id),
                    FOREIGN KEY(parent_id) REFERENCES revisions(id)
                );
                CREATE TABLE IF NOT EXISTS plans (
                    id TEXT PRIMARY KEY, project_id TEXT NOT NULL, revision_id TEXT NOT NULL,
                    created REAL NOT NULL, document TEXT NOT NULL, sha256 TEXT NOT NULL,
                    UNIQUE(project_id,id),
                    FOREIGN KEY(project_id,revision_id) REFERENCES revisions(project_id,id)
                );
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY, project_id TEXT NOT NULL, plan_id TEXT NOT NULL,
                    job_id TEXT NOT NULL UNIQUE, created REAL NOT NULL,
                    FOREIGN KEY(project_id,plan_id) REFERENCES plans(project_id,id)
                );
                CREATE INDEX IF NOT EXISTS revisions_project ON revisions(project_id,sequence DESC);
                CREATE INDEX IF NOT EXISTS plans_project ON plans(project_id,created DESC);
                CREATE INDEX IF NOT EXISTS runs_project ON runs(project_id,created DESC);
            ''')
            connection.execute('PRAGMA user_version=1')

    @contextmanager
    def _connection(self, *, write=False):
        connection = sqlite3.connect(self.path,timeout=5)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute('PRAGMA foreign_keys=ON')
            connection.execute('PRAGMA busy_timeout=5000')
            if write: connection.execute('BEGIN IMMEDIATE')
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _project(connection, project_id):
        row = connection.execute('SELECT * FROM projects WHERE id=?',(project_id,)).fetchone()
        if row is None: raise KeyError(project_id)
        return dict(row)

    @staticmethod
    def _revision(row):
        record = dict(row)
        encoded = record.pop('document')
        if hashlib.sha256(encoded.encode('utf-8')).hexdigest() != record['sha256']:
            raise ValueError('Stored world revision checksum mismatch')
        record['document'] = json.loads(encoded)
        return record

    @staticmethod
    def _limit(value):
        if type(value) is not int or not 1<=value<=1000: raise ValueError('Limit must be an integer from 1 to 1000')
        return value

    def create_project(self, document):
        normalized = normalize_document(document)
        encoded, created = _dump(normalized), time.time()
        project_id, revision_id = uuid.uuid4().hex, uuid.uuid4().hex
        digest = hashlib.sha256(encoded.encode('utf-8')).hexdigest()
        with self._connection(write=True) as connection:
            connection.execute('INSERT INTO projects VALUES(?,?,?,?,?)',
                               (project_id,None,normalized['title'],created,created))
            connection.execute('INSERT INTO revisions VALUES(?,?,?,?,?,?,?,?)',
                (revision_id,project_id,None,1,created,normalized['title'],encoded,digest))
            connection.execute('UPDATE projects SET head_revision=? WHERE id=?',(revision_id,project_id))
        return self.get_revision(project_id,revision_id)

    def revise(self, project_id, parent_revision, document):
        validate_id(project_id,'project ID')
        validate_id(parent_revision,'parent revision ID')
        normalized = normalize_document(document)
        encoded, created = _dump(normalized), time.time()
        revision_id = uuid.uuid4().hex
        digest = hashlib.sha256(encoded.encode('utf-8')).hexdigest()
        with self._connection(write=True) as connection:
            project = self._project(connection,project_id)
            if project['head_revision'] != parent_revision: raise RevisionConflict(project['head_revision'])
            row = connection.execute('SELECT sequence FROM revisions WHERE project_id=? AND id=?',
                                     (project_id,parent_revision)).fetchone()
            if row is None: raise KeyError(parent_revision)
            connection.execute('INSERT INTO revisions VALUES(?,?,?,?,?,?,?,?)',
                (revision_id,project_id,parent_revision,row['sequence']+1,created,normalized['title'],encoded,digest))
            cursor = connection.execute('UPDATE projects SET head_revision=?,title=?,updated=? WHERE id=? AND head_revision=?',
                (revision_id,normalized['title'],created,project_id,parent_revision))
            if cursor.rowcount != 1: raise RevisionConflict(self._project(connection,project_id)['head_revision'])
        return self.get_revision(project_id,revision_id)

    def get_project(self, project_id):
        validate_id(project_id,'project ID')
        with self._connection() as connection: return self._project(connection,project_id)

    def list_projects(self, limit=100):
        with self._connection() as connection:
            return [dict(row) for row in connection.execute('SELECT * FROM projects ORDER BY updated DESC,id LIMIT ?',
                                                           (self._limit(limit),))]

    def get_revision(self, project_id, revision_id=None):
        validate_id(project_id,'project ID')
        if revision_id is not None: validate_id(revision_id,'revision ID')
        with self._connection() as connection:
            project = self._project(connection,project_id)
            revision_id = revision_id or project['head_revision']
            row = connection.execute('SELECT * FROM revisions WHERE project_id=? AND id=?',
                                     (project_id,revision_id)).fetchone()
            if row is None: raise KeyError(revision_id)
            return self._revision(row)

    def history(self, project_id, limit=1000):
        validate_id(project_id,'project ID')
        with self._connection() as connection:
            self._project(connection,project_id)
            rows = connection.execute('SELECT id,project_id,parent_id,sequence,created,title,sha256 FROM revisions '
                                      'WHERE project_id=? ORDER BY sequence DESC LIMIT ?',
                                      (project_id,self._limit(limit)))
            return [dict(row) for row in rows]

    def save_plan(self, project_id, revision_id, plan):
        validate_id(project_id,'project ID'); validate_id(revision_id,'revision ID')
        plan = finite_json(plan)
        if not isinstance(plan,dict): raise ValueError('Plan must be a JSON object')
        for name, expected in (('project_id',project_id),('revision_id',revision_id)):
            if name in plan and plan[name] != expected: raise ValueError('Plan '+name+' does not match its revision')
        encoded, created = _dump(plan),time.time()
        ident = uuid.uuid4().hex
        with self._connection(write=True) as connection:
            self._project(connection,project_id)
            if not connection.execute('SELECT id FROM revisions WHERE project_id=? AND id=?',
                                      (project_id,revision_id)).fetchone(): raise KeyError(revision_id)
            connection.execute('INSERT INTO plans VALUES(?,?,?,?,?,?)',
                (ident,project_id,revision_id,created,encoded,hashlib.sha256(encoded.encode('utf-8')).hexdigest()))
        return self.get_plan(project_id,ident)

    def get_plan(self, project_id, plan_id):
        validate_id(project_id,'project ID'); validate_id(plan_id,'plan ID')
        with self._connection() as connection:
            row = connection.execute('SELECT * FROM plans WHERE project_id=? AND id=?',(project_id,plan_id)).fetchone()
            if row is None: raise KeyError(plan_id)
            record = dict(row)
            encoded = record.pop('document')
            if hashlib.sha256(encoded.encode('utf-8')).hexdigest() != record['sha256']:
                raise ValueError('Stored plan checksum mismatch')
            record['plan'] = json.loads(encoded)
            return record

    def plans(self, project_id, limit=100):
        validate_id(project_id,'project ID')
        with self._connection() as connection:
            self._project(connection,project_id)
            return [dict(row) for row in connection.execute('SELECT id,project_id,revision_id,created,sha256 '
                'FROM plans WHERE project_id=? ORDER BY created DESC,id LIMIT ?', (project_id,self._limit(limit)))]

    def link_run(self, project_id, plan_id, job_id, *, run_id=None):
        validate_id(project_id,'project ID'); validate_id(plan_id,'plan ID'); validate_id(job_id,'job ID')
        ident = validate_id(run_id,'run ID') if run_id is not None else uuid.uuid4().hex
        with self._connection(write=True) as connection:
            if not connection.execute('SELECT id FROM plans WHERE project_id=? AND id=?',
                                      (project_id,plan_id)).fetchone(): raise KeyError(plan_id)
            prior = connection.execute('SELECT * FROM runs WHERE job_id=?',(job_id,)).fetchone()
            if prior:
                if prior['project_id'] != project_id or prior['plan_id'] != plan_id:
                    raise ValueError('Job is already linked to a different plan')
                ident = prior['id']
            else:
                connection.execute('INSERT INTO runs VALUES(?,?,?,?,?)',
                                   (ident,project_id,plan_id,job_id,time.time()))
            row = connection.execute('SELECT runs.*,plans.revision_id FROM runs JOIN plans ON plans.id=runs.plan_id '
                                     'WHERE runs.id=?',(ident,)).fetchone()
            return dict(row)

    def runs(self, project_id, limit=100):
        validate_id(project_id,'project ID')
        with self._connection() as connection:
            self._project(connection,project_id)
            return [dict(row) for row in connection.execute('SELECT runs.*,plans.revision_id FROM runs '
                'JOIN plans ON plans.id=runs.plan_id WHERE runs.project_id=? ORDER BY runs.created DESC,runs.id LIMIT ?',
                (project_id,self._limit(limit)))]
