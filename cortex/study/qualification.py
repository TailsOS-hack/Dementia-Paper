"""Custodian-side feasibility checks, before image access or external inference.

This proposed amendment operates only on already linked, pseudonymous records.
It grants no permissions, does not release outcomes and does not replace any
Round 3 review or required verification. Run only in a protected environment.
"""
from collections import Counter,defaultdict
import re
import unicodedata

REVIEWS=('rights','ethics','deidentification','crosswalk','pretraining','provider_mapping',
         'institution_independence','reference_standard')
USED=('besga','3935636','dataverse29352','dvn29352','harvard29352','ds007561','ds004712',
      'ds003592','mendeley','alzaset','oasisjpeg','oasis1jpeg',
      'ds007857','ds004173','ds004332','ds004856','ds004711','ds005123','ds004718',
      'onharmony','michiganneuraldistinctiveness','mrart','dallaslifespan',
      'agerisk','lpphk','lepetitprincehongkong','socialrewardandnonsocialrewardprocessing',
      'dcmqage','dcmqaphilipsenh','dfspspiritsub01','22697454','icbm152','mni152')
ROLES=('development','external')
FIELDS=('age','sex','education','reported_group','scanner','field_strength','protocol')


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def canonical(value):
    require(isinstance(value,str) and value and value==value.strip(),'Canonical nonempty key required')
    return value


def source_form(name):
    chars=unicodedata.normalize('NFKC',canonical(name)).casefold()
    return ''.join(ch for ch in chars if ch.isalnum())


def history(name):
    """Catch familiar first-party and mirrored names in addition to custodian registries."""
    key=source_form(name)
    require(key,'A source needs a resolvable canonical name')
    return any(old in key for old in USED)


def endpoint(visit):
    status=visit['cognitive_status']
    cause=visit['etiology']
    if status=='normal' and cause=='none':
        return 'CN'
    if status=='dementia' and cause=='AD':
        return 'AD'
    if status=='MCI' and visit.get('mci_defined') is True:
        return 'MCI'
    return None


def index(scans,visits):
    """Commit to a series and assessment date before inspecting status or etiology."""
    if not visits:
        return None,'no_assessment'
    clinical=[s for s in scans if s.get('complete_t1') is True and s.get('structural_3d') is True]
    if not clinical:
        return None,'no_eligible_t1'
    # Eligibility concerns acquisition suitability only. Later technical
    # failures are counted against the benchmark at this exact series.
    for s in sorted(clinical,key=lambda x:(x['day'],-x['blind_quality'],x['series'])):
        candidates=sorted({a['day'] for a in visits},key=lambda d:(abs(d-s['day']),d))
        day=candidates[0]
        gap=abs(day-s['day'])
        if gap>180:
            continue
        group=[a for a in visits if a['day']==day]
        if len({(a['cognitive_status'],a['etiology'],a.get('mci_defined')) for a in group})!=1:
            return None,'conflicting_same_day_reference'
        arm=endpoint(group[0])
        if arm is None:
            return None,'outside_endpoint'
        if not all(a.get('verified_reference') is True for a in group):
            return None,'unverified_reference'
        return dict(person=s['person'],source=s['source'],institution=s['institution'],site=s['site'],
                    series=s['series'],role=s['role'],group=arm,gap=gap,within_90=gap<=90,
                    missing=[k for k in FIELDS if s.get(k) in (None,'','unknown','not_reported')]),None
    return None,'outside_window'


def preflight(scans,visits,*,reviews,blocked_people,blocked_pixels,aliases):
    """Keep row-level output with the custodian, even when no errors are found."""
    require(set(reviews)==set(REVIEWS) and all(re.fullmatch('[0-9a-f]{64}',h or '') for h in reviews.values()),
            'Require digests of the eight completed independent review artifacts')
    require(isinstance(blocked_people,set) and isinstance(blocked_pixels,set) and aliases,
            'Explicit historical registries and source aliases required')
    # Passing digests is no substitute for an independent review of their contents.
    people,clinical=defaultdict(list),defaultdict(list)
    linkage,sites,institutions,images={},{},{},{}
    series=set()
    blockers=set()
    for s in scans:
        for k in ('person','site','institution','series','source','local_key'):
            canonical(s[k])
        person=s['person']
        require(type(s['day']) is int and type(s['blind_quality']) is int and s['role'] in ROLES,
                'Invalid timing, quality or site role')
        require(s['source'] in aliases and canonical(aliases[s['source']]),'Unresolved provider alias')
        require(s.get('linkage_verified') is True and s.get('permission_verified') is True,
                'Independent source or identity verification missing')
        pixel=s['pixel_digest']
        require(re.fullmatch('[0-9a-f]{64}',pixel or ''),'Missing canonical pixel digest')
        source=aliases[s['source']]
        if history(source) or history(s['source']) or pixel in blocked_pixels or person in blocked_people:
            blockers.add(person)
        # Canonical provider names may differ only by spacing, case or punctuation.
        source=source_form(source)
        local=(source,s['local_key'])
        require(linkage.setdefault(local,person)==person,'Conflicting person crosswalk')
        require(images.setdefault(pixel,person)==person,'Identical image assigned to different people')
        key=(source,s['series'])
        require(key not in series,'Repeated series key')
        series.add(key)
        require(sites.setdefault(s['site'],s['institution'])==s['institution'],'Site identity conflict')
        require(institutions.setdefault(s['institution'],s['role'])==s['role'],'Institution crosses roles')
        people[person].append(s)
    for v in visits:
        require(v['person'] in people and type(v['day']) is int,'Orphan assessment or invalid timing')
        clinical[v['person']].append(v)
    selected=[]
    exclusions=Counter()
    for pid,series_rows in sorted(people.items()):
        if pid in blockers:
            exclusions['historical_or_pretraining_overlap']+=1
            continue
        if len({r['role'] for r in series_rows})>1:
            exclusions['multiple_partitions']+=1
            continue
        row,reason=index(series_rows,clinical[pid])
        if reason:
            exclusions[reason]+=1
        else:
            selected.append(row)
    counts=Counter((d['role'],d['institution'],d['site'],d['group']) for d in selected)
    both={}
    for role in ROLES:
        site_groups=defaultdict(set)
        for r in selected:
            if r['role']==role:
                site_groups[(r['institution'],r['site'])].add(r['group'])
        both[role]=len({institution for (institution,_),groups in site_groups.items()
                        if {'AD','CN'}.issubset(groups)})
    missing=Counter(f for row in selected for f in row['missing'])
    incomplete={role:False for role in ROLES}
    for row in selected:
        for arm in ('AD','CN'):
            if not counts[row['role'],row['institution'],row['site'],arm]:
                incomplete[row['role']]=True
    require(len(people)==sum(exclusions.values())+len(selected),'Unreconciled flow')
    return dict(unique_people=len(people),counts=counts,excluded=exclusions,missing=missing,
                primary_private=selected,same_index_90=sum(r['within_90'] for r in selected),
                sites_with_both_classes=both,minimum_institutions=all(n>=2 for n in both.values()),
                incomplete_site_strata=incomplete,
                authorized_to_train=False,external_release_allowed=False)


def disclosure(report,floor):
    """Conservative review screen. No keys, cells, margins or totals are exported."""
    require(type(floor) is int and floor>0,'Independently review the applicable minimum cell rule')
    return dict(has_eligible_records=bool(report['primary_private']),
                minimum_institutions=report['minimum_institutions'],
                incomplete_site_strata=any(report['incomplete_site_strata'].values()),
                requires_suppression=any(n<floor for n in report['counts'].values()),
                needs_review=True,external_release_allowed=False)
