"""Stripe transport/signature tests. All response/event objects are fixtures."""
import hashlib
import hmac
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from commerce import CommerceError, CommerceStore, StripeCheckout


class StripeBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = CommerceStore(Path(self.temp.name)/'commerce.sqlite3')
        self.user = self.store.create_user('one@example.test','correct horse battery staple')
        self.now = 1793664000
        self.provider = StripeCheckout(self.store,'sk_test_fixture','whsec_fixture','https://vfx.example.test',clock=lambda:self.now)

    def tearDown(self): self.temp.cleanup()

    def signature(self,body,timestamp=None):
        timestamp = self.now if timestamp is None else timestamp
        digest = hmac.new(b'whsec_fixture',str(timestamp).encode()+b'.'+body,hashlib.sha256).hexdigest()
        return 't='+str(timestamp)+',v1='+digest

    def test_disabled_payment_cannot_create_local_entitlement(self):
        provider = StripeCheckout(self.store)
        self.assertFalse(provider.available)
        with self.assertRaises(CommerceError) as cm: provider.create_checkout(self.user['id'],'desktop_commercial')
        self.assertEqual(cm.exception.status,503)
        self.assertEqual(self.store.account(self.user['id'])['licenses'],[])

    def test_raw_signature_and_timestamp_are_required(self):
        body = b'{"id":"evt_fixture","type":"fixture.ignored","data":{"object":{}}}'
        self.assertEqual(self.provider.handle_webhook(body,self.signature(body))['status'],'ignored')
        for changed,signature in ((body+b' ',self.signature(body)),(body,'t=1,v1=wrong'),
                                  (body,'t='+str(self.now)+',v1=не-ascii'),
                                  (body,self.signature(body,self.now-301)),(body,self.signature(body,self.now+301))):
            with self.assertRaises(CommerceError): self.provider.handle_webhook(changed,signature)

    def test_checkout_uses_fixed_server_price_and_provider_redirect(self):
        class ProviderFixture:
            def __enter__(self): return self
            def __exit__(self,*args): pass
            def read(self,size): return json.dumps({'id':'cs_fixture','url':'https://checkout.stripe.com/c/pay/cs_fixture'}).encode()
        captured = []
        def fixture(request,timeout): captured.append(request); return ProviderFixture()
        with patch('commerce.payments.urlopen',fixture): result = self.provider.create_checkout(self.user['id'],'desktop_commercial')
        self.assertEqual(result['mode'],'test')
        self.assertIn(b'unit_amount%5D=35000',captured[0].data)
        self.assertEqual(captured[0].get_header('Idempotency-key'),'vfx-order-'+result['order_id'])
        self.assertEqual(self.store.account(self.user['id'])['licenses'],[])


if __name__=='__main__': unittest.main()
