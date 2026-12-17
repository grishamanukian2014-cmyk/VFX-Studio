"""Domain tests only. Payment objects below are explicit provider fixtures."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from commerce import CommerceError, CommerceStore


class CommerceStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.now = datetime(2026,11,3,tzinfo=timezone.utc).timestamp()
        self.store = CommerceStore(Path(self.temp.name)/'commerce.sqlite3',clock=lambda:self.now)
        self.user = self.store.create_user('one@example.test','correct horse battery staple')
        self.other = self.store.create_user('two@example.test','another very long password')

    def tearDown(self): self.temp.cleanup()

    def paid(self,product='cloud_creator',event_id='evt_fixture_paid'):
        order = self.store.create_order(self.user['id'],product)
        self.store.attach_checkout(order['id'],'cs_fixture_'+order['id'])
        event = {'id':event_id,'type':'checkout.session.completed','data':{'object':{
            'id':'cs_fixture_'+order['id'],'mode':'payment','payment_status':'paid',
            'payment_intent':'pi_fixture_'+order['id'],'client_reference_id':order['id'],
            'amount_total':order['amount_cents'],'currency':'usd',
            'metadata':{'order_id':order['id'],'user_id':self.user['id'],'product_id':product}}}}
        return order,event

    def reserve(self,key='request_test_123',seconds=15,user=None):
        return self.store.reserve_generation((user or self.user)['id'],key,seconds,{'prompt':'test'})

    def test_accounts_sessions_and_secrets_are_not_public(self):
        authenticated = self.store.authenticate(' ONE@EXAMPLE.TEST ','correct horse battery staple')
        self.assertEqual(authenticated,self.user)
        token = self.store.create_session(self.user['id'])
        self.assertEqual(self.store.user_for_session(token)['id'],self.user['id'])
        self.assertIsNone(self.store.user_for_session(token+'wrong'))
        with sqlite3.connect(self.store.path) as db:
            self.assertNotEqual(db.execute('SELECT password FROM users LIMIT 1').fetchone()[0],'correct horse battery staple')
            self.assertNotEqual(db.execute('SELECT digest FROM sessions LIMIT 1').fetchone()[0],token)
        db.close()
        self.store.revoke_session(token)
        self.assertIsNone(self.store.user_for_session(token))
        with self.assertRaises(CommerceError) as cm: self.store.authenticate('missing@example.test','correct horse battery staple')
        self.assertEqual(cm.exception.status,401)

    def test_password_constraints_and_duplicate_account(self):
        for password in ('short','a'*257):
            with self.assertRaises(CommerceError): self.store.create_user('bad@example.test',password)
        with self.assertRaises(CommerceError): self.store.create_user('ONE@example.test','another password that is long')

    def test_session_expires(self):
        token = self.store.create_session(self.user['id'])
        self.now += 30*86400+1
        self.assertIsNone(self.store.user_for_session(token))

    def test_ownership_is_enforced(self):
        ident = 'a'*32
        self.store.own_asset(self.user['id'],ident)
        self.assertTrue(self.store.user_asset(self.user['id'],ident))
        self.assertFalse(self.store.user_asset(self.other['id'],ident))
        with self.assertRaises(CommerceError): self.store.own_asset(self.other['id'],ident)
        reservation = self.reserve()
        self.store.bind_job(reservation['id'],'job_1')
        with self.assertRaises(CommerceError): self.store.get_owned_job(self.other['id'],'job_1')

    def test_free_month_and_duration(self):
        with self.assertRaises(CommerceError): self.reserve(seconds=15.1)
        r = self.reserve()
        self.store.bind_job(r['id'],'job_1')
        self.store.complete_generation(r['id'])
        self.store.release_generation(r['id']) # A completed render cannot release consumed quota.
        self.assertEqual(self.store.account(self.user['id'])['cloud']['remaining'],0)
        with self.assertRaises(CommerceError): self.reserve('request_second_1')
        self.now = datetime(2026,12,1,tzinfo=timezone.utc).timestamp()
        self.assertEqual(self.store.account(self.user['id'])['cloud']['remaining'],1)
        self.reserve('request_december')

    def test_failure_release_and_retry_idempotency(self):
        r = self.reserve()
        self.assertEqual(self.reserve()['id'],r['id'])
        with self.assertRaises(CommerceError): self.reserve(seconds=14)
        self.store.release_generation(r['id'])
        self.store.release_generation(r['id'])
        self.assertEqual(self.store.account(self.user['id'])['cloud']['remaining'],1)
        with self.assertRaises(CommerceError) as cm: self.reserve()
        self.assertEqual(cm.exception.status,409)
        self.reserve('request_new_1234')

    def test_concurrent_reservations_cannot_double_spend(self):
        def work(index):
            try: return self.reserve('concurrent_'+str(index))['id']
            except CommerceError: return None
        with ThreadPoolExecutor(max_workers=8) as pool: results = list(pool.map(work,range(16)))
        self.assertEqual(sum(value is not None for value in results),1)
        self.assertEqual(len(self.store.pending_reservations()),1)

    def test_bind_is_idempotent_but_cannot_reassign_job(self):
        r = self.reserve()
        self.store.bind_job(r['id'],'job_1')
        self.store.bind_job(r['id'],'job_1')
        with self.assertRaises(CommerceError): self.store.bind_job(r['id'],'job_2')

    def test_admin_catalog_is_persistent_and_paid_order_is_snapshot(self):
        self.assertFalse(self.store.is_admin(self.user['id']))
        self.store.promote_user('one@example.test')
        self.assertTrue(self.store.is_admin(self.user['id']))
        order,event = self.paid('desktop_commercial')
        self.store.update_plan('desktop_commercial',{'amount_cents':40000,'activation_slots':4})
        self.assertEqual(order['amount_cents'],35000)
        self.store.apply_payment_event(event)
        license = self.store.account(self.user['id'])['licenses'][0]
        self.assertEqual(license['slots'],3)
        reopened = CommerceStore(self.store.path)
        self.assertEqual(next(p for p in reopened.public_catalog() if p['id']=='desktop_commercial')['amount_cents'],40000)
        for changes in ({'amount_cents':True},{'amount_cents':-1},{'currency':'eur'},{'unknown':1}):
            with self.assertRaises(CommerceError): self.store.update_plan('desktop_commercial',changes)

    def test_lowering_free_limit_preserves_consumed_usage(self):
        r = self.reserve(); self.store.bind_job(r['id'],'job_1'); self.store.complete_generation(r['id'])
        self.store.update_plan('free',{'generations_per_month':0})
        self.assertEqual(self.store.account(self.user['id'])['cloud']['remaining'],0)
        self.store.update_plan('free',{'generations_per_month':2})
        self.assertEqual(self.store.account(self.user['id'])['cloud']['remaining'],1)

    def test_only_paid_verified_order_can_grant_pass(self):
        order,event = self.paid()
        for field,value in (('amount_total',1),('currency','eur'),('id','cs_wrong')):
            bad = json.loads(json.dumps(event)); bad['data']['object'][field] = value
            with self.assertRaises(CommerceError): self.store.apply_payment_event(bad)
            self.assertFalse(self.store.account(self.user['id'])['cloud']['download_allowed'])
        self.assertEqual(self.store.apply_payment_event(event)['status'],'paid')
        self.assertEqual(self.store.apply_payment_event(event)['status'],'duplicate')
        account = self.store.account(self.user['id'])
        self.assertEqual(account['cloud']['remaining'],11) # 10 paid + unused monthly free.
        self.assertTrue(account['cloud']['download_allowed'])
        self.assertEqual(account['cloud']['passes'][0]['expires'],self.now+30*86400)

    def test_payment_metadata_and_unpaid_checkout_do_not_grant(self):
        _,event = self.paid()
        unpaid = json.loads(json.dumps(event)); unpaid['data']['object']['payment_status']='unpaid'
        self.assertEqual(self.store.apply_payment_event(unpaid)['status'],'ignored')
        event['id']='evt_later_paid'; event['data']['object']['metadata']['user_id']=self.other['id']
        with self.assertRaises(CommerceError): self.store.apply_payment_event(event)
        self.assertFalse(self.store.account(self.user['id'])['cloud']['download_allowed'])

    def test_paid_cloud_unlocks_free_original_and_refund_revokes(self):
        free = self.reserve(); self.store.bind_job(free['id'],'free_job'); self.store.complete_generation(free['id'])
        self.assertFalse(self.store.can_download(self.user['id'],'free_job'))
        _,event = self.paid(); self.store.apply_payment_event(event)
        self.assertTrue(self.store.can_download(self.user['id'],'free_job'))
        refund = {'id':'evt_fixture_refund','type':'charge.refunded','data':{'object':{
            'payment_intent':event['data']['object']['payment_intent'],'amount_refunded':2900}}}
        self.store.apply_payment_event(refund)
        self.assertFalse(self.store.can_download(self.user['id'],'free_job'))

    def test_refund_before_checkout_event_cannot_resurrect_purchase(self):
        _,event = self.paid()
        self.store.apply_payment_event({'id':'evt_early_refund','type':'charge.refunded','data':{'object':{
            'payment_intent':event['data']['object']['payment_intent'],'amount_refunded':2900}}})
        self.assertEqual(self.store.apply_payment_event(event)['status'],'revoked')
        self.assertFalse(self.store.account(self.user['id'])['cloud']['download_allowed'])

    def test_desktop_purchase_does_not_grant_cloud(self):
        _,event = self.paid('desktop_noncommercial'); self.store.apply_payment_event(event)
        account = self.store.account(self.user['id'])
        self.assertEqual(len(account['licenses']),1)
        self.assertEqual(account['licenses'][0]['edition'],'noncommercial')
        self.assertFalse(account['cloud']['download_allowed'])
        self.assertEqual(account['cloud']['remaining'],1)
        self.assertEqual(self.store.account(self.other['id'])['licenses'],[])

    def test_paid_job_download_survives_pass_expiry(self):
        _,event = self.paid(); self.store.apply_payment_event(event)
        r = self.reserve(); self.store.bind_job(r['id'],'paid_job'); self.store.complete_generation(r['id'])
        self.now += 31*86400
        self.assertFalse(self.store.account(self.user['id'])['cloud']['download_allowed'])
        self.assertTrue(self.store.can_download(self.user['id'],'paid_job'))

    def test_released_bound_key_only_returns_old_job(self):
        r = self.reserve(); self.store.bind_job(r['id'],'cancelled_job'); self.store.release_generation(r['id'])
        self.assertEqual(self.reserve()['job_id'],'cancelled_job')
        self.assertEqual(self.store.account(self.user['id'])['cloud']['remaining'],1)
        with self.assertRaises(CommerceError): self.store.bind_job(r['id'],'fresh_job')

    def test_webhook_can_arrive_before_checkout_response_attachment(self):
        order,event = self.paid()
        with self.store._connection(write=True) as db:
            db.execute('UPDATE orders SET checkout_session_id=NULL WHERE id=?',(order['id'],))
        self.assertEqual(self.store.apply_payment_event(event)['status'],'paid')
        # Finishing the initial checkout request remains idempotent.
        self.store.attach_checkout(order['id'],event['data']['object']['id'])
        self.assertTrue(self.store.account(self.user['id'])['cloud']['download_allowed'])

    def test_admin_description_and_duration_limits(self):
        result = self.store.update_plan('free',{'description':'Новые правила плана','max_seconds':30})
        self.assertEqual(result['description'],'Новые правила плана')
        with self.assertRaises(CommerceError): self.store.update_plan('free',{'max_seconds':301})


if __name__=='__main__': unittest.main()
