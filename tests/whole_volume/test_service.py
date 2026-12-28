"""Loopback security, one-shot results, cancellation, series choice and flat images."""
import io
import time
import tempfile
from pathlib import Path
import unittest
import zipfile

import numpy as np
import nibabel as nib
from cortex import server
from cortex.make_demo import make_demo
from cortex.scene import build, decode
from cortex.dicom_io import DicomError


def example(root, delta=0):
    x=np.arange(13*11*7,dtype='f').reshape(13,11,7)+delta
    n=root/'sample.nii.gz'
    nib.save(nib.Nifti1Image(x,np.eye(4)),n)
    make_demo(n,root/'test.zip')
    return (root/'test.zip').read_bytes()


class TestService(unittest.TestCase):
    def setUp(self):
        server.purge()
        server.port=13919
        self.origin='http://127.0.0.1:13919'
        self.client=server.app.test_client()
        self.headers={'X-Cortex':server.key,'Origin':self.origin,
                      'X-Research-Input':'deidentified-t1','Content-Type':'application/octet-stream'}
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp=Path(folder.name)
        self.payload=example(self.tmp)

    def tearDown(self):
        server.purge()

    def send(self,payload,headers=None):
        return self.client.post('/api/analyze',base_url=self.origin,
                                headers=headers or self.headers,data=payload)

    def get(self,sub,key):
        return self.client.get('/api/'+sub+'/'+key,base_url=self.origin,headers=self.headers)

    def wait(self,key):
        for _ in range(300):
            data=self.get('status',key).get_json()
            if data.get('ready') or data.get('error') or data.get('choices'):
                return data
            time.sleep(.1)
        self.fail('Worker timed out.')

    def test_origin_and_permissions(self):
        for k,v in [('Origin','http://unrelated.invalid'),('Sec-Fetch-Site','cross-site'),
                    ('X-Cortex','wrong'),('X-Research-Input','')]:
            self.assertEqual(self.send(self.payload,{**self.headers,k:v}).status_code,403)
        self.assertEqual(self.send(self.payload,{**self.headers,'Host':'unrelated.invalid'}).status_code,400)
        self.assertEqual(self.send(b'').status_code,413)
        self.assertEqual(self.send(self.payload,{**self.headers,'X-Series':'not-a-number'}).status_code,400)
        self.assertIsNone(server.current)

    def test_no_prediction_on_single(self):
        with zipfile.ZipFile(io.BytesIO(self.payload)) as z:
            raw=z.read(z.namelist()[0])
        meta,layers=decode(build(raw))
        self.assertIsNone(meta['analysis'])
        self.assertEqual(meta['mode'],'flat')
        self.assertEqual(layers['original'].shape,(1,11,13))
        self.assertFalse(layers['heat'].any())

    def test_one_retrieval(self):
        uid=self.send(self.payload).get_json()['job']
        status=self.wait(uid)
        self.assertTrue(status.get('ready'),status)
        r=self.get('result',uid)
        meta,layers=decode(r.data)
        self.assertIn('no-store',r.headers['Cache-Control'])
        self.assertIn("connect-src 'self'",r.headers['Content-Security-Policy'])
        self.assertFalse(meta['heat'])
        self.assertEqual(len(layers['original']),7)
        self.assertEqual(self.get('result',uid).status_code,410)
        self.assertIsNone(server.current.scene)

    def test_cancel_interrupt(self):
        uid=self.send(self.payload).get_json()['job']
        job=server.current
        self.client.post('/api/cancel/'+uid,base_url=self.origin,headers=self.headers)
        self.assertTrue(job.cancelled)
        self.assertEqual(self.get('result',uid).status_code,410)
        for _ in range(50):
            if not job.process:
                break
            time.sleep(.1)
        self.assertIsNone(job.process)
        self.assertIsNone(job.scene)

    def test_invalid_and_multi_series(self):
        key=self.send(b'private fixture string').get_json()['job']
        error=self.wait(key)
        self.assertNotIn('private fixture string',str(error))
        self.assertIn('error',error)
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,'w') as out:
            for i,x in enumerate([self.payload,example(self.tmp,12)]):
                with zipfile.ZipFile(io.BytesIO(x)) as z:
                    for f in z.namelist():
                        out.writestr(str(i)+'/'+f,z.read(f))
        key2=self.send(buf.getvalue()).get_json()['job']
        self.assertEqual(self.get('status',key).status_code,404)
        choices=self.wait(key2)['choices']
        self.assertEqual(len(choices),2)
        self.assertEqual(choices[0]['spacing'],[1,1,1])
        self.assertNotIn('Template',str(choices))
        key3=self.send(buf.getvalue(),{**self.headers,'X-Series':'2'}).get_json()['job']
        self.assertTrue(self.wait(key3).get('ready'))


if __name__=='__main__':
    unittest.main()
