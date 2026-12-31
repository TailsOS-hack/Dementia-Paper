"""Synthetic signed fields, matched replacements and uncertainty checks."""
from copy import deepcopy
from unittest import TestCase

import numpy as np
from scipy.ndimage import gaussian_filter
import torch

from cortex.study import reconciled_field_check as audit, reconciled_fields as analysis
from test_center_training import roster
from test_center_explain import array,make,explain,lock


def cases(missing=False):
    rows = roster()
    records = []
    for i,v in enumerate(rows):
        if not v['accepted']:
            records.append(None)
            continue
        record = {}
        for j,k in enumerate(analysis.ARMS):
            w = .01*(i+j)
            a = {s:w for s in analysis.FIELDS}
            b = {s:w**2 for s in analysis.FIELDS}
            item = dict(intensity=a,all=b)
            if (missing and i<12) or (i+j)%6 == 1:
                item = None
            record[k] = dict(edit=item)
        records.append(record)
    return rows,records


class Fields(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_matched_interventions(self):
        x = array()
        blurred = gaussian_filter(x,(0,1.5,1.5,1.5),mode='constant',cval=0.)
        np.testing.assert_array_equal(blurred,audit.smoothing(x))
        for kind in ('E','V'):
            net = make(kind,cut=None)
            raw = lock.predict(net.models,x,kind)
            doc,field = explain.inspect(net,x,raw,731003,blurred)
            second = make(kind,cut=None)
            args = [second.models, second.params, x, blurred, 0, 'Adaptive'+kind, doc, field, raw]
            err, edits = audit.verify_one(*args)
            self.assertLessEqual(err,1.e-6)
            self.assertEqual(edits,12 if doc['edit'] else 0)
            field[3,4,5] += .01
            with self.assertRaises(ValueError):
                audit.verify_one(*args)

    def test_edge_zero_and_negative_field(self):
        x = array()
        for v in (-1.,0.):
            z = np.full(x.shape[1:],v)
            self.assertEqual(audit.controls(x,z,0,None),[])
            with self.assertRaises(ValueError):
                audit.controls(x,z,0,{})

    def test_same_masks_without_primary_expansion(self):
        x = array()
        field = np.random.default_rng(23).normal(size=x.shape[1:])
        masks, details = explain.match(x,field,731003+5)
        other = audit.controls(x,field,5,details)
        self.assertEqual(len(other),6)
        for j, (a,b) in enumerate(zip(masks,other,strict=True)):
            np.testing.assert_array_equal(a,b)
            if j:
                self.assertFalse((masks[0] & b).any())
        details['count'] += 1
        with self.assertRaises(ValueError):
            audit.controls(x,field,5,details)

    def test_summary_and_empty_group(self):
        for missing in (True,False):
            rows, records = cases(missing)
            t = analysis.summarize(rows,records,137)
            self.assertEqual(audit.validate_table(rows,records,t,137),64)
            self.assertEqual(t['models']['E']['intensity_relative']['estimate'] is None,missing)
            wrong = deepcopy(t)
            wrong['support']['COB']['V'] -= 1
            with self.assertRaises(ValueError):
                audit.validate_table(rows,records,wrong,137)
            t['models']['V']['all_high']['estimate'] = 51.
            with self.assertRaises(ValueError):
                audit.validate_table(rows,records,t,137)
            records[0] = None
            with self.assertRaises(ValueError):
                analysis.summarize(rows,records,137)

    def test_replacement_direction_and_dose(self):
        scores = [.2,.9,.3,.6,.9,.8]
        dose = [.9,.8,1.,1.,2.,2.]
        entry = dict(explain.effects(.75,scores),dose=.9,matched_dose=1.5)
        audit.verify_effect(scores,dose,.75,entry)
        for k in entry:
            with self.assertRaises(ValueError):
                audit.verify_effect(scores,dose,.75,dict(entry,**{k:entry[k]+.02}))
