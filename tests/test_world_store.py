"""Real SQLite author revision tests; no inference fixture or model imports."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from world import WorldStore, RevisionConflict, normalize_document
from world.validation import finite_json


HERO = '1'*32
SHOT = '2'*32
FACT = '3'*32


def document():
    return {'title':'Режиссёрский проект','script':'  Сцена 1.\nГерой теряет меч.\n\n  ',
        'world_description':'Мир с двумя лунами.','style':'Реалистичный свет.',
        'entities':[{'id':HERO,'kind':'character','name':'Герой','properties':{'cloak':'blue'}}],
        'facts':[{'id':FACT,'entity_id':HERO,'property':'sword','value':False,'story_from':3,
                  'source':'director','citation':'Сцена 1, последнее предложение'}],
        'shots':[{'id':SHOT,'story_time':4,'brief':'Герой оглядывается','entity_ids':[HERO]}]}


class WorldValidationTests(unittest.TestCase):
    def test_original_prose_preserved_and_generated_ids_survive_normalization(self):
        original = document()
        original['entities'].append({'name':'Мост','kind':'location'})
        normalized = normalize_document(original)
        self.assertEqual(normalized['script'],original['script'])
        self.assertNotIn('id',original['entities'][1])
        self.assertEqual(normalized,normalize_document(normalized))
        self.assertEqual(normalized['entities'][0]['id'],HERO)
        self.assertEqual(len(normalized['entities'][1]['id']),32)

    def test_unconfirmed_observations_are_distinct_from_director_facts(self):
        original = document()
        original['facts'].extend([
            {'entity_id':HERO,'property':'sword','value':True,'source':'assumption'},
            {'entity_id':HERO,'property':'sword','value':True,'source':'analysis'}])
        normalized = normalize_document(original)
        self.assertEqual([fact['source'] for fact in normalized['facts']],['director','assumption','analysis'])
        self.assertFalse(normalized['facts'][0]['value'])

    def test_invalid_links_ranges_unknown_fields_and_nonfinite_data_rejected(self):
        changed = []
        value = document(); value['facts'][0]['entity_id']='f'*32; changed.append(value)
        value = document(); value['facts'][0].update(story_from=10,story_to=3); changed.append(value)
        value = document(); value['shots'][0]['entity_ids']=['f'*32]; changed.append(value)
        value = document(); value['shots'][0]['constraints']=[{'kind':'shape','mode':'required','target_id':'f'*32}]; changed.append(value)
        value = document(); value['shots'][0]['inputs']={'source':'C:/private/file.mp4'}; changed.append(value)
        value = document(); value['shots'][0]['scene_frame']=1; changed.append(value)
        value = document(); value['shots'][0]['story_time']=True; changed.append(value)
        value = document(); value['facts'][0]['source']='AI-approved'; changed.append(value)
        value = document(); value['entities'][0]['properties']['invalid']=float('nan'); changed.append(value)
        value = document(); value['entities'][0]['properties']['invalid']=float('inf'); changed.append(value)
        value = document(); value['entities'].append(deepcopy(value['entities'][0])); changed.append(value)
        value = document(); value['auto_generate']=True; changed.append(value)
        for value in changed:
            with self.subTest(value=value), self.assertRaises(ValueError): normalize_document(value)

    def test_limits_reject_cycles_oversize_and_non_json_objects(self):
        cyclic = []; cyclic.append(cyclic)
        for value in (cyclic,{'x':b'bytes'},{'x':set()}, {1:'numeric key'}):
            with self.assertRaises(ValueError): finite_json(value)
        with self.assertRaises(ValueError): finite_json({'x':'large'},max_bytes=3)
        nested = 1
        for _ in range(34): nested = [nested]
        with self.assertRaises(ValueError): finite_json(nested)


class WorldStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.store = WorldStore(self.folder)

    def test_revisions_persist_after_reopen_and_return_detached_documents(self):
        first = self.store.create_project(document())
        project = first['project_id']
        changed = deepcopy(first['document']); changed['script'] += 'Новая сцена.'
        second = self.store.revise(project,first['id'],changed)
        self.assertEqual(second['parent_id'],first['id'])
        self.assertEqual(second['sequence'],2)
        first['document']['script'] = 'mutated return value'
        changed['script'] = 'mutated caller data'
        reopened = WorldStore(self.folder)
        self.assertEqual(reopened.get_revision(project,first['id'])['document']['script'],document()['script'])
        self.assertTrue(reopened.get_revision(project)['document']['script'].endswith('Новая сцена.'))
        self.assertEqual([r['sequence'] for r in reopened.history(project)],[2,1])
        self.assertEqual(reopened.get_project(project)['head_revision'],second['id'])
        self.assertEqual(reopened.list_projects()[0]['id'],project)

    def test_concurrent_updates_have_one_winner_and_do_not_lose_author_changes(self):
        first = self.store.create_project(document())
        barrier = threading.Barrier(2)
        def save(title):
            changed = deepcopy(first['document']); changed['title'] = title
            barrier.wait()
            try: return self.store.revise(first['project_id'],first['id'],changed)
            except RevisionConflict as error: return error
        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(save,['A','B']))
        winners = [value for value in outcomes if isinstance(value,dict)]
        conflicts = [value for value in outcomes if isinstance(value,RevisionConflict)]
        self.assertEqual((len(winners),len(conflicts)),(1,1))
        self.assertEqual(conflicts[0].current_revision,winners[0]['id'])
        self.assertEqual(len(self.store.history(first['project_id'])),2)

    def test_failed_validation_and_stale_parent_leave_database_unchanged(self):
        first = self.store.create_project(document())
        invalid = deepcopy(first['document']); invalid['facts'][0]['entity_id']='f'*32
        with self.assertRaises(ValueError): self.store.revise(first['project_id'],first['id'],invalid)
        with self.assertRaises(RevisionConflict): self.store.revise(first['project_id'],'e'*32,first['document'])
        self.assertEqual(self.store.get_project(first['project_id'])['head_revision'],first['id'])
        self.assertEqual(len(self.store.history(first['project_id'])),1)

    def test_plan_and_job_lineage_remains_on_its_original_revision(self):
        first = self.store.create_project(document())
        project = first['project_id']
        plan = self.store.save_plan(project,first['id'],{'mode':'manual','shot_id':SHOT,'selected':['edges']})
        job = '4'*32
        run = self.store.link_run(project,plan['id'],job)
        self.assertEqual(self.store.link_run(project,plan['id'],job),run)
        changed = deepcopy(first['document']); changed['style']='Новый свет'
        second = self.store.revise(project,first['id'],changed)
        reopened = WorldStore(self.folder)
        self.assertEqual(reopened.runs(project)[0]['revision_id'],first['id'])
        self.assertNotEqual(reopened.runs(project)[0]['revision_id'],second['id'])
        plan['plan']['selected'].append('depth')
        self.assertEqual(reopened.get_plan(project,plan['id'])['plan']['selected'],['edges'])
        self.assertEqual(reopened.plans(project)[0]['id'],plan['id'])

    def test_plan_cannot_borrow_a_different_project_revision_or_job(self):
        one = self.store.create_project(document())
        two = self.store.create_project(document())
        with self.assertRaises(KeyError): self.store.save_plan(one['project_id'],two['id'],{})
        with self.assertRaises(ValueError): self.store.save_plan(one['project_id'],one['id'],{'project_id':two['project_id']})
        a = self.store.save_plan(one['project_id'],one['id'],{})
        b = self.store.save_plan(two['project_id'],two['id'],{})
        self.store.link_run(one['project_id'],a['id'],'5'*32)
        with self.assertRaises(ValueError): self.store.link_run(two['project_id'],b['id'],'5'*32)
        self.assertEqual(self.store.runs(two['project_id']),[])
        with self.assertRaises(ValueError): self.store.get_project("' OR 1=1 --")

    def test_sql_rollback_and_checksums_detect_storage_corruption(self):
        first = self.store.create_project(document())
        with self.assertRaises(RuntimeError):
            with self.store._connection(write=True) as connection:
                connection.execute('UPDATE projects SET title=? WHERE id=?',('should rollback',first['project_id']))
                raise RuntimeError('write interrupted')
        self.assertEqual(self.store.get_project(first['project_id'])['title'],document()['title'])
        with closing(sqlite3.connect(self.store.path)) as connection, connection:
            connection.execute('UPDATE revisions SET document=? WHERE id=?',(json.dumps({'corrupt':True}),first['id']))
        with self.assertRaisesRegex(ValueError,'checksum'): self.store.get_revision(first['project_id'])

    def test_future_schema_is_not_silently_overwritten(self):
        with closing(sqlite3.connect(self.store.path)) as connection, connection: connection.execute('PRAGMA user_version=999')
        with self.assertRaisesRegex(ValueError,'schema'): WorldStore(self.folder)
        with closing(sqlite3.connect(self.store.path)) as connection, connection:
            self.assertEqual(connection.execute('PRAGMA user_version').fetchone()[0],999)


if __name__ == '__main__': unittest.main()
