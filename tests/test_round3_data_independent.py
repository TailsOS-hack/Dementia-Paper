"""Independent synthetic tests of identity and phenotype admission boundaries."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from research.dementia_round3.data import digest, match_assessments, sha256_file, validate_manifest


def synthetic_inventory_manifest():
    inventory = {"sources": [{"source_id": "synthetic_source", "source_family_id": "synthetic_family",
        "access_status": "authorized_and_acquired", "terms_sha256": "a"*64,
        "identity_review_sha256": "b"*64, "diagnostic_mapping_sha256": "c"*64}]}
    rows = []
    layout = [("train", "devA"), ("train", "devB"), ("tune", "devA"),
              ("calibration", "devB"), ("external", "externalA"), ("external", "externalB")]
    for partition, institution in layout:
        for label in (0, 1):
            pid = f"synthetic_{partition}_{institution}_{label}"
            assessment = {"patient_id": pid, "assessment_date": "2026-01-01",
                "cognitive_status": "dementia" if label else "normal",
                "etiology": "AD" if label else "none", "reference_standard": "synthetic_clinical_reference"}
            rows.append({**assessment, "source_id": "synthetic_source", "site_id": institution,
                "institution_id": institution, "partition": partition, "diagnosis": label,
                "scan_id": pid+"_scan", "scan_date": "2026-01-02", "assessment_gap_days": 1,
                "matched_assessment_sha256": digest(assessment), "volume_path": "/synthetic/not-read.nii.gz",
                "volume_sha256": digest([pid, "raw"]), "canonical_volume_sha256": digest([pid, "canonical"]),
                "modality": "T1w", "full_brain": True, "previously_evaluated": False})
    return inventory, {"patients": rows,
        "scan_assessment_evidence": {"scans": {"path": "/synthetic/scans.json", "sha256": "e"*64},
                                     "assessments": {"path": "/synthetic/assessments.json", "sha256": "f"*64}, "matching_sha256": "a"*64},
        "cross_source_identity_review": {"status": "reviewed", "evidence_sha256": "d"*64},
        "provider_mapping_review": {"status": "reviewed"}}


class IndependentRound3DataTests(unittest.TestCase):
    def audit(self, inventory, manifest):
        # Metadata-only probes deliberately perform no real-volume read or
        # authorization. common.assess_data_gate independently blocks this mode.
        return validate_manifest(manifest, inventory, verify_files=False)

    def test_positive_synthetic_metadata_and_exact_duplicate_guard(self):
        inv, manifest = synthetic_inventory_manifest()
        self.assertEqual(self.audit(inv, manifest)["status"], "passed")
        manifest["patients"][-1]["patient_id"] = manifest["patients"][0]["patient_id"]
        self.assertEqual(self.audit(inv, manifest)["status"], "blocked")

    def test_patient_whitespace_alias_rejected(self):
        inv, manifest = synthetic_inventory_manifest()
        manifest["patients"][-1]["patient_id"] = manifest["patients"][0]["patient_id"]+" "
        self.assertEqual(self.audit(inv, manifest)["status"], "blocked")

    def test_institution_whitespace_cannot_make_seen_site_fresh(self):
        inv, manifest = synthetic_inventory_manifest()
        for row in manifest["patients"]:
            if row["site_id"] == "externalA":
                row["institution_id"] = "devA "
        self.assertEqual(self.audit(inv, manifest)["status"], "blocked")

    def test_source_family_is_required_for_historical_exclusion(self):
        inv, manifest = synthetic_inventory_manifest()
        del inv["sources"][0]["source_family_id"]
        self.assertEqual(self.audit(inv, manifest)["status"], "blocked")

    def test_assessment_and_review_digests_must_be_sha256(self):
        inv, manifest = synthetic_inventory_manifest()
        manifest["patients"][0]["matched_assessment_sha256"] = "reviewed"
        self.assertEqual(self.audit(inv, manifest)["status"], "blocked")
        inv, manifest = synthetic_inventory_manifest()
        inv["sources"][0]["diagnostic_mapping_sha256"] = "reviewed"
        self.assertEqual(self.audit(inv, manifest)["status"], "blocked")

    def test_historical_institution_cannot_become_never_seen_external(self):
        inv, manifest = synthetic_inventory_manifest()
        historical = copy.deepcopy(manifest["patients"][0])
        historical.update(patient_id="synthetic_prior_study_patient", partition="historical",
            site_id="prior_site_name", institution_id="externalA", previously_evaluated=True,
            volume_sha256=digest("different_prior_raw"), canonical_volume_sha256=digest("different_prior_canonical"))
        manifest["patients"].append(historical)
        self.assertEqual(self.audit(inv, manifest)["status"], "blocked")

    def test_source_aliases_cannot_make_an_old_cohort_fresh(self):
        from research.dementia_round3.data import HISTORICAL_FAMILIES
        from research.dementia_round3.source_history import unavailable_for_external
        self.assertIn("harvard_dataverse_29352", HISTORICAL_FAMILIES)
        for raw in ["Harvard-Dataverse 29352 v2", "10.7910/DVN/29352", "dvn_29352.2",
                    "Ｍａｓｃａｌｉ２０１５", "29352", "Besga-v3", "ALZASET", "Mendeley mirror",
                    "Legacy-Augmented JPEG", "DS 007561", "openneuro.ds004173.v1.0.2",
                    "BrainLat_Dataset_NewIDs", "ReD-Lat", "Syn51549340", "FOMO260K/PT010_BrainLat",
                    "10.1038/s41597-023-02806-8", "10.25452/figshare.plus.26075713.v1",
                    "10.1038/s41597-025-04586-9", "BMCBR", "Beijing MRI Center for Brain Research"]:
            for key in ("source_family_id", "source_id", "aliases"):
                inv, manifest = synthetic_inventory_manifest()
                source = inv["sources"][0]
                source[key] = [raw] if key == "aliases" else raw
                for p in manifest["patients"]:
                    p["source_id"] = source["source_id"]
                    p["volume_path"] = "/synthetic/renamed_" + p["scan_id"] + ".nii.gz"
                self.assertIn("external_subject_or_source_already_observed", self.audit(inv, manifest)["blockers"])
        clean = dict(source_id="novel", source_family_id="newstudy")
        self.assertFalse(unavailable_for_external(clean))
        for alias in [None, {}, "invalid", ["---"], [3]]:
            self.assertTrue(unavailable_for_external(dict(clean, aliases=alias)))

    def test_mci_mixed_or_missing_reference_cannot_be_replaced_by_later_ad(self):
        early = {"patient_id": "syntheticA", "scan_id": "early", "scan_date": "2020-01-01"}
        late = {**early, "scan_id": "late", "scan_date": "2022-01-01"}
        ad = {"patient_id": "syntheticA", "assessment_date": "2022-01-01", "cognitive_status": "dementia",
              "etiology": "AD", "reference_standard": "clinical"}
        first = dict(ad, assessment_date="2020-01-01")
        cn = dict(first, cognitive_status="normal", etiology="none")
        for visits in [[dict(first, cognitive_status="MCI")], [dict(first, etiology="mixed")],
                       [first, cn], [dict(first, reference_standard="")]]:
            result = match_assessments([late, early], [ad, *visits])
            self.assertEqual(result, match_assessments([early, late], [*visits, ad]))
            self.assertEqual(result["counts"], {"primary_patients": 0, "repeat_scans": 0, "excluded_scans": 2})
            self.assertIn("index_ineligible_no_replacement", [r["reason"] for r in result["exclusions"]])
        valid = match_assessments([early, late], [cn, ad])
        self.assertEqual(valid["primary"][0]["diagnosis"], 0)
        self.assertEqual(len(valid["repeatability"]), 1)
        self.assertEqual(match_assessments([early, late], [ad])["primary"][0]["scan_id"], "late")

    def test_malformed_scan_key_and_equivalent_dates(self):
        scan = dict(patient_id="syntheticA", scan_id="one", scan_date="2027-01-01")
        with self.assertRaises(ValueError):
            match_assessments([scan, dict(scan, scan_id=3)], [])
        cn = dict(patient_id="syntheticA", cognitive_status="normal", etiology="none",
                  reference_standard="clinical", assessment_date="2027-01-01")
        ad = dict(cn, cognitive_status="dementia", etiology="AD", assessment_date="20270101")
        result = match_assessments([scan], [cn, ad])
        self.assertEqual(result["exclusions"][0]["reason"], "conflicting_same_day_assessments")

    def test_ninety_day_subset_cannot_substitute_a_different_timepoint(self):
        scans = [dict(patient_id="syntheticA", scan_id=k, scan_date=v) for k,v in
                 [("earlier","2020-04-01"), ("later","2022-04-01")]]
        visits = [dict(patient_id="syntheticA", cognitive_status="normal", etiology="none",
                       reference_standard="clinical", assessment_date=d) for d in ["2020-01-01", "2022-03-30"]]
        self.assertEqual(match_assessments(scans, visits)["primary"][0]["assessment_gap_days"], 91)
        short = match_assessments(scans, visits, maximum_days=90)
        self.assertEqual(short["primary"], [])
        self.assertEqual(short["repeatability"], [])
        self.assertEqual(len(short["exclusions"]), 2)
        visits[0]["assessment_date"] = "2020-01-02"
        self.assertEqual(match_assessments(scans, visits, maximum_days=90)["primary"][0]["scan_id"], "earlier")

    def test_bound_scan_institution_cannot_be_relabelled_in_manifest(self):
        import nibabel as nib
        import numpy as np
        inv, manifest = synthetic_inventory_manifest()
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for kind in ("terms", "identity_review", "diagnostic_mapping"):
                evidence = folder/f"synthetic_{kind}.json"
                evidence.write_text(json.dumps({"synthetic_test_only": True, "kind": kind}))
                source = inv["sources"][0]
                source[kind+"_sha256"] = sha256_file(evidence)
                source.setdefault("review_artifacts", {})[kind] = {"path": str(evidence), "sha256": sha256_file(evidence)}
            for kind in ("cross_source_identity_review", "provider_mapping_review"):
                evidence = folder/f"synthetic_{kind}.json"
                evidence.write_text(json.dumps({"synthetic_test_only": True, "kind": kind}))
                manifest[kind].update(reviewer="synthetic_fixture", evidence_path=str(evidence), evidence_sha256=sha256_file(evidence))
            scans, assessments = [], []
            for i, row in enumerate(manifest["patients"]):
                voxels = np.full((4, 4, 4), i+1., dtype=np.float32)
                path = folder/f"synthetic_{i}.nii.gz"
                nib.save(nib.Nifti1Image(voxels, np.eye(4)), path)
                row["volume_path"] = str(path)
                row["volume_sha256"] = sha256_file(path)
                row["canonical_volume_sha256"] = hashlib.sha256(voxels.astype("<f4").tobytes(order="C")+np.eye(4, dtype="<f8").tobytes()).hexdigest()
                a = {k: row[k] for k in ("patient_id", "assessment_date", "cognitive_status", "etiology", "reference_standard")}
                row["matched_assessment_sha256"] = digest(a)
                assessments.append(a)
                derived = {"assessment_date", "cognitive_status", "etiology", "reference_standard", "diagnosis", "assessment_gap_days", "matched_assessment_sha256"}
                scans.append({k: v for k, v in row.items() if k not in derived})
            scan_path, assessment_path = folder/"scans.json", folder/"assessments.json"
            scan_path.write_text(json.dumps(scans)); assessment_path.write_text(json.dumps(assessments))
            manifest["scan_assessment_evidence"] = {"scans": {"path": str(scan_path), "sha256": sha256_file(scan_path)},
                "assessments": {"path": str(assessment_path), "sha256": sha256_file(assessment_path)},
                "matching_sha256": digest(match_assessments(scans, assessments))}
            self.assertEqual(validate_manifest(manifest, inv, verify_files=True)["status"], "passed")
            # A later visit outside the matching window must still be screened.
            original_match = copy.deepcopy(manifest["scan_assessment_evidence"])
            for exposure in [dict(previously_evaluated=True), dict(source_id="unregistered")]:
                later = {**scans[-1], "scan_date": "2027-09-01","scan_id":"repeat",**exposure}
                all_scans = [*scans,later]
                scan_path.write_text(json.dumps(all_scans))
                manifest["scan_assessment_evidence"]["scans"]["sha256"] = sha256_file(scan_path)
                manifest["scan_assessment_evidence"]["matching_sha256"] = digest(match_assessments(all_scans, assessments))
                audit = validate_manifest(manifest, inv, verify_files=True)
                self.assertIn("external_subject_or_source_already_observed", audit["blockers"])
                self.assertNotIn("scan_assessment_matching_does_not_reproduce", audit["blockers"])
            scan_path.write_text(json.dumps(scans))
            manifest["scan_assessment_evidence"] = original_match
            self.assertEqual(validate_manifest(manifest, inv, verify_files=True)["status"], "passed")
            for row in manifest["patients"]:
                if row["site_id"] == "externalA":
                    row["institution_id"] = "unbound_institution_alias"
            result = validate_manifest(manifest, inv, verify_files=True)
            self.assertIn("scan_assessment_matching_does_not_reproduce", result["blockers"])

    def test_manifest_integer_label_must_agree_with_clinical_phenotype(self):
        inv, manifest = synthetic_inventory_manifest()
        manifest["patients"][0]["cognitive_status"] = "normal"
        manifest["patients"][0]["etiology"] = "none"
        manifest["patients"][0]["diagnosis"] = 1
        # Preserve both class counts by selecting another AD row as CN. The
        # rejection must derive from phenotype inconsistency, not absent class.
        manifest["patients"][1]["diagnosis"] = 0
        self.assertEqual(self.audit(inv, manifest)["status"], "blocked")

    def test_same_day_identical_labels_missing_reference_order_invariant(self):
        scan = {"patient_id": "syntheticA", "scan_id": "s1", "scan_date": "2026-01-01"}
        good = {"patient_id": "syntheticA", "assessment_date": "2026-01-01", "cognitive_status": "normal", "etiology": "none", "reference_standard": "clinical"}
        missing = {k: v for k, v in good.items() if k != "reference_standard"}
        self.assertEqual(match_assessments([scan], [good, missing]), match_assessments([scan], [missing, good]))

    def test_frozen_earlier_tie_and_repeatability_unit(self):
        scans = [{"patient_id": "syntheticA", "scan_id": "s2", "scan_date": "2026-01-20"},
                 {"patient_id": "syntheticA", "scan_id": "s1", "scan_date": "2026-01-10"}]
        before = {"patient_id": "syntheticA", "assessment_date": "2026-01-01", "cognitive_status": "normal", "etiology": "none", "reference_standard": "clinical"}
        after = {**before, "assessment_date": "2026-01-19", "cognitive_status": "dementia", "etiology": "AD"}
        result = match_assessments(scans, [after, before])
        self.assertEqual(result["counts"], {"primary_patients": 1, "repeat_scans": 1, "excluded_scans": 0})
        self.assertEqual(result["primary"][0]["scan_id"], "s1")
        self.assertEqual(result["primary"][0]["diagnosis"], 0)
        self.assertEqual(result, match_assessments(list(reversed(scans)), [before, after]))

    def test_conflicting_same_day_diagnosis_is_excluded(self):
        scan = {"patient_id": "syntheticA", "scan_id": "s1", "scan_date": "2026-01-01"}
        cn = {"patient_id": "syntheticA", "assessment_date": "2026-01-01", "cognitive_status": "normal", "etiology": "none", "reference_standard": "clinical"}
        ad = {**cn, "cognitive_status": "dementia", "etiology": "AD"}
        r = match_assessments([scan], [cn, ad])
        self.assertEqual(r["primary"], [])
        self.assertEqual(r["exclusions"][0]["reason"], "conflicting_same_day_assessments")


if __name__ == "__main__":
    unittest.main()
