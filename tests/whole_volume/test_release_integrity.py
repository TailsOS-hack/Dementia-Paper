"""Entirely artificial arrays, clocks and source handles."""
from copy import deepcopy
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import nibabel as nib
import numpy as np

from cortex.study import brainlat_release as src, overlap, release_integrity as ri, release_recheck as check


def token(n):
    return sha256(str(n).encode()).hexdigest()


def record(pos, loc, basis):
    return dict(store=pos, index=loc, clean=token('clean'+str(basis)),
                pixel=token('grid'+str(basis)), objects=[token(basis)]*2)


def sample():
    return [record(0,0,1), record(0,1,2), record(0,2,2), record(1,0,1), record(2,0,1),
            record(2,1,3)]


class DuplicateAccounting(TestCase):
    def test_all_members_of_each_component(self):
        a = sample()
        matched = ri.pairs(a)
        self.assertEqual(matched, check.literal(a))
        self.assertEqual(len(matched), 4)
        self.assertEqual(check.exclude(a,matched), [[0,1,2],[0],[0]])
        self.assertEqual(check.exclude(a,[]), [[],[],[]])

    def test_no_double_counting_of_aliases(self):
        plain = [record(0,i,i) for i in range(20)]
        self.assertEqual(ri.pairs(plain), [])
        self.assertEqual(ri.earlier_matches(plain,[(token(3),token('grid4'))]), [3,4])

    def test_different_digests_and_exact_ambiguity(self):
        original = [record(0,0,1),record(1,0,2)]
        for files,clean,grid in product([False,True],repeat=3):
            a=deepcopy(original)
            if files:
                a[0]['objects'][1]=a[1]['objects'][0]
            for k,duplicate in [('clean',clean),('pixel',grid)]:
                if duplicate:
                    a[0][k]=a[1][k]
            observed = ri.pairs(a)
            self.assertEqual(observed,check.literal(a))
            if not grid and (files or clean):
                with self.assertRaises(ValueError):
                    check.exclude(a,observed)

    def test_transformed_and_pilot_flags_are_not_accepted_silently(self):
        s = dict(images=5,possible=10,flagged=1,comparable=4,passes={
            k:dict(hits=1,tested=3,skipped=7,directly_compared=2) for k in ('full','trimmed')})
        self.assertEqual(check.confirm_transform(s,{(2,4):['full','trimmed']},3,2), [(0,2)])
        for flag in ({(0,2):['full','trimmed']},{(2,4):['trimmed']},{}):
            with self.assertRaises(ValueError):
                check.confirm_transform(s,flag,3,2)
        s['passes']['full']['tested']=10
        with self.assertRaises(ValueError):
            check.confirm_transform(s,{(2,4):['full','trimmed']},3,2)

    def test_independent_canonical_conversion(self):
        with TemporaryDirectory() as d:
            for i, orient in enumerate(product((-1,1), repeat=3)):
                matrix = np.eye(4)
                matrix[:3,:3] = np.diag(orient)[[2,0,1]]
                values = np.arange(120, dtype='i2').reshape(6,5,4)
                path = Path(d)/f'example{i}.nii'
                image = nib.Nifti1Image(values,matrix)
                image.header.set_slope_inter(.25,2.)
                nib.save(image,path)
                receipt = path.with_suffix('.json')
                doc = dict(index=i,archive=token(i),paths=['header-a','header-b'],
                           objects=[token('first'),token('second')],accepted=True,clean=ri.digest(path))
                src.store(receipt,src.packed(doc))
                fields = dict(index=i,source=doc['archive'],objects=doc['objects'],clean=doc['clean'],
                              receipt=ri.digest(receipt),pixel=overlap.pixel(path))
                check.verify_file(path,fields,{'header-a','header-b'})
                fields['pixel']=token('altered')
                with self.assertRaises(ValueError):
                    check.verify_file(path,fields,{'header-a','header-b'})
