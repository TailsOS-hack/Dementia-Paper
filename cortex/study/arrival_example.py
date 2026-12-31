"""Invented technical observations. Does not read files or run diagnostics."""
from __future__ import annotations

import json
import sys

from .arrival_audit import Referral, Review, Observation, evaluate


def fixture():
    # Y and N are definitive agreements. A means disagreement resolved to
    # yes, B means disagreement resolved to no and ? remains unresolved.
    patterns = {
        'Y': ('yes', 'yes', None),
        'N': ('no', 'no', None),
        'A': ('no', 'yes', 'yes'),
        'B': ('yes', 'no', 'no'),
        '?': ('unknown', 'yes', 'unknown'),
    }
    consecutive = [
        ('', 'no_export', None),
        ('Y', 'not_attempted', None),
        ('BN', 'reader_stop', None),
        ('YN', 'choice_open', None),
        ('YY', 'visible', 2),
        ('AY', 'after_entry_stop', 1),
        ('NY', 'visible', 1),
        ('?', 'visible', 1),
        ('B', 'inspection_only', 1),
        ('Y?', 'after_entry_stop', 2),
        ('?B', 'unobserved', None),
        ('N', 'after_entry_stop', 1),
    ]
    challenge = [('YN', 'after_entry_stop', 2), ('N?', 'visible', 2)]
    referrals, ratings, observations = [], [], []
    for site, sample, cases in ((1, 'consecutive', consecutive),
                                (1, 'challenge', challenge),
                                (2, 'consecutive', [('', 'no_export', None)])):
        for symbols, state, choice in cases:
            person = len(referrals) + 1
            referrals.append(Referral(person, site, sample, len(symbols)))
            for j, symbol in enumerate(symbols, start=1):
                ratings.append(Review(person, j, *patterns[symbol]))
            observations.append(Observation(person, state, choice))
    return referrals, ratings, observations


if __name__ == '__main__':
    if len(sys.argv) != 1:
        raise SystemExit('Synthetic example takes no input.')
    print(json.dumps(dict(scope='Fictional workflow only', groups=evaluate(*fixture())),
                     indent=2, allow_nan=False))
